#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "behaviortree_cpp_v3/bt_factory.h"
#include "behaviortree_cpp_v3/control_node.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_behavior_tree/plugins/action/compute_path_to_pose_action.hpp"
#include "nav2_behavior_tree/plugins/action/follow_path_action.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "tf2/time.h"
#include "tf2_ros/buffer.h"

namespace
{
using BT::NodeStatus;
using geometry_msgs::msg::PoseStamped;
using geometry_msgs::msg::Quaternion;
using nav_msgs::msg::OccupancyGrid;
using nav_msgs::msg::Path;

constexpr char kMapFrame[] = "map";
constexpr char kBaseFrame[] = "trunk";
constexpr double kGoalXY = 0.23;
constexpr double kGoalYaw = 0.25;
constexpr double kGoalSettleTime = 0.25;
constexpr double kSettleTfMaxAge = 0.18;
constexpr double kPermitPeriod = 0.08;
constexpr double kTau = 6.283185307179586;
constexpr int kMaxFrontierChoices = 96;
constexpr std::size_t kFrontierMemory = 16;
constexpr double kFrontierCooldown = 30.0;
constexpr double kObservedGrowth = 0.25;  // m², not merely a new map publication
constexpr int kMaxDirectChoices = 32;

struct XY
{
  double x;
  double y;
};

struct Cell
{
  int x;
  int y;
};

constexpr std::array<Cell, 4> kNeighbors{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};

template<typename Point>
XY xy(const Point & point)
{
  return {point.x, point.y};
}

double square(double number)
{
  return number * number;
}

double distanceSquared(XY a, XY b)
{
  return square(a.x - b.x) + square(a.y - b.y);
}

double yaw(const Quaternion & q)
{
  const double norm = square(q.x) + square(q.y) + square(q.z) + square(q.w);
  if (!std::isfinite(norm) || norm < 1e-12) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), norm - 2.0 * (square(q.y) + square(q.z)));
}

Quaternion heading(double angle)
{
  Quaternion q;
  q.z = std::sin(angle * 0.5);
  q.w = std::cos(angle * 0.5);
  return q;
}

// SLAM Toolbox and Nav2 StaticLayer use an axis-aligned occupancy grid in map.
class Grid
{
public:
  explicit Grid(const OccupancyGrid & map)
  : map_(map), origin_(xy(map.info.origin.position)), resolution_(map.info.resolution) {}

  bool valid() const
  {
    const auto & q = map_.info.origin.orientation;
    const auto count = std::uint64_t{map_.info.width} * map_.info.height;
    return map_.header.frame_id == kMapFrame && count != 0 &&
           count <= std::numeric_limits<int>::max() && count == map_.data.size() &&
           std::isfinite(origin_.x) && std::isfinite(origin_.y) &&
           std::isfinite(resolution_) && resolution_ > 0.0 &&
           q.x == 0.0 && q.y == 0.0 && q.z == 0.0 && std::abs(q.w) == 1.0;
  }

  int width() const {return static_cast<int>(map_.info.width);}
  int height() const {return static_cast<int>(map_.info.height);}
  std::size_t size() const {return map_.data.size();}
  double resolution() const {return resolution_;}

  bool inside(Cell c) const
  {
    return c.x >= 0 && c.y >= 0 && c.x < width() && c.y < height();
  }

  std::optional<Cell> cell(XY p) const
  {
    p = gridXY(p);
    if (!(p.x >= 0.0 && p.y >= 0.0 && p.x < width() && p.y < height())) {
      return std::nullopt;
    }
    return Cell{static_cast<int>(p.x), static_cast<int>(p.y)};
  }

  XY center(Cell c) const
  {
    return {origin_.x + (c.x + 0.5) * resolution_, origin_.y + (c.y + 0.5) * resolution_};
  }

  int index(Cell c) const {return c.y * width() + c.x;}
  Cell at(int i) const {return {i % width(), i / width()};}
  int value(Cell c) const {return inside(c) ? map_.data[index(c)] : -1;}

  // Traverse every crossed cell, including both neighbors at a diagonal corner.
  bool freeSegment(XY from, XY to) const
  {
    const auto start = cell(from);
    const auto end = cell(to);
    if (!start || !end || value(*start) != 0) {
      return false;
    }
    Cell at = *start;
    from = gridXY(from);
    to = gridXY(to);
    const double dx = to.x - from.x;
    const double dy = to.y - from.y;
    const int sx = dx > 0.0 ? 1 : -1;
    const int sy = dy > 0.0 ? 1 : -1;
    const double infinity = std::numeric_limits<double>::infinity();
    const double step_x = dx != 0.0 ? 1.0 / std::abs(dx) : infinity;
    const double step_y = dy != 0.0 ? 1.0 / std::abs(dy) : infinity;
    double tx = dx != 0.0 ? (at.x + (sx > 0) - from.x) / dx : infinity;
    double ty = dy != 0.0 ? (at.y + (sy > 0) - from.y) / dy : infinity;
    while (at.x != end->x || at.y != end->y) {
      if (at.x == end->x) {
        tx = infinity;
      }
      if (at.y == end->y) {
        ty = infinity;
      }
      if (tx < ty - 1e-10) {
        at.x += sx;
        tx += step_x;
      } else if (ty < tx - 1e-10) {
        at.y += sy;
        ty += step_y;
      } else {
        if (value({at.x + sx, at.y}) != 0 || value({at.x, at.y + sy}) != 0) {
          return false;
        }
        at.x += sx;
        at.y += sy;
        tx += step_x;
        ty += step_y;
      }
      if (value(at) != 0) {
        return false;
      }
    }
    return true;
  }

private:
  XY gridXY(XY p) const
  {
    return {(p.x - origin_.x) / resolution_, (p.y - origin_.y) / resolution_};
  }

  const OccupancyGrid & map_;
  XY origin_;
  double resolution_;
};

struct Frontier
{
  XY stance;
  XY edge;
};

struct FrontierAttempt
{
  XY stance;
  double retry_after;
  double observed_area;
};

// The search only ranks stances. NavFn on the inflated KnownFree costmap is
// still required to find a path, and FollowPath/RPP and the guard own motion.
class FrontierSearch
{
public:
  std::optional<Frontier> choose(
    const Grid & grid, XY robot, XY goal, const std::optional<XY> & hint,
    const std::vector<FrontierAttempt> & tried)
  {
    const auto start = grid.cell(robot);
    if (!start || grid.value(*start) != 0) {
      return std::nullopt;
    }
    distances_.assign(grid.size(), -1);
    queue_.clear();
    queue_.push_back(grid.index(*start));
    distances_[queue_.front()] = 0;
    for (std::size_t i = 0; i < queue_.size(); ++i) {
      const int index = queue_[i];
      const Cell c = grid.at(index);
      for (const auto & d : kNeighbors) {
        const Cell neighbor{c.x + d.x, c.y + d.y};
        if (grid.value(neighbor) == 0 && distances_[grid.index(neighbor)] < 0) {
          const int adjacent = grid.index(neighbor);
          distances_[adjacent] = distances_[index] + 1;
          queue_.push_back(adjacent);
        }
      }
    }

    const double r = grid.resolution();
    const int inset = static_cast<int>(std::ceil(0.32 / r));
    const int lateral = static_cast<int>(std::ceil(0.15 / r));
    // A stance should leave space for a turn after the next map update.
    // Keep the known-free requirement, but rank away from occupied cells
    // inside the pivot radius of the rear leg. Unknown cells still define frontiers.
    constexpr double kKnownFreeRadius = 0.24;
    constexpr double kPivotRadius = 0.41;
    const int clearance = static_cast<int>(std::ceil(kPivotRadius / r));
    double best_score = std::numeric_limits<double>::infinity();
    std::optional<Frontier> best;
    for (const int index : queue_) {
      const Cell edge = grid.at(index);
      for (const auto & outward : kNeighbors) {
        if (grid.value({edge.x + outward.x, edge.y + outward.y}) != -1) {
          continue;
        }
        const XY edge_point = grid.center(edge);
        const double goal_cost = std::sqrt(distanceSquared(edge_point, goal)) +
          (hint ? 0.25 * std::sqrt(distanceSquared(edge_point, *hint)) : 0.0);
        for (const int offset : {0, lateral, -lateral}) {
          const Cell stance{
            edge.x - inset * outward.x + offset * outward.y,
            edge.y - inset * outward.y - offset * outward.x};
          if (!grid.inside(stance)) {
            continue;
          }
          const int steps = distances_[grid.index(stance)];
          const double score = goal_cost + 0.35 * steps * r;
          if (steps < 0 || score >= best_score) {
            continue;
          }
          const XY point = grid.center(stance);
          if (distanceSquared(robot, point) < square(0.16) ||
            std::any_of(tried.begin(), tried.end(), [point](const FrontierAttempt & attempt) {
              return distanceSquared(attempt.stance, point) < square(0.08);
            }) || !grid.freeSegment(point, edge_point))
          {
            continue;
          }
          bool clear = true;
          double wall_distance2 = square(kPivotRadius);
          for (int y = -clearance; clear && y <= clearance; ++y) {
            for (int x = -clearance; x <= clearance; ++x) {
              const double d2 = (square(x) + square(y)) * square(r);
              if (d2 > wall_distance2 && d2 > square(kKnownFreeRadius)) {
                continue;
              }
              const int occupancy = grid.value({stance.x + x, stance.y + y});
              if (occupancy != 0 && d2 <= square(kKnownFreeRadius)) {
                clear = false;
                break;
              }
              if (occupancy > 0 && d2 < wall_distance2) {
                wall_distance2 = d2;
              }
            }
          }
          const double adjusted = score + 4.0 * (kPivotRadius - std::sqrt(wall_distance2));
          if (clear && adjusted < best_score) {
            best = Frontier{point, edge_point};
            best_score = adjusted;
          }
        }
      }
    }
    return best;
  }

private:
  std::vector<int> distances_;
  std::vector<int> queue_;
};

// Humble's stock halt() only cancels an accepted goal. Resolve a pending goal
// acknowledgement first so cancel just after dispatch still reaches the server.
template<class Stock>
class CourseAction : public Stock
{
public:
  using Stock::Stock;

  void halt() override
  {
    if (this->future_goal_handle_) {
      const auto & future = *this->future_goal_handle_;
      if (this->callback_group_executor_.spin_until_future_complete(future, this->server_timeout_) ==
        rclcpp::FutureReturnCode::SUCCESS)
      {
        this->goal_handle_ = future.get();
      } else {
        RCLCPP_ERROR(this->node_->get_logger(), "No goal response during halt of %s",
          this->action_name_.c_str());
        on_lost_ack();
      }
      this->future_goal_handle_.reset();
    }
    Stock::halt();
    // Do not let another controller leg acquire a lease while an older
    // handle might still own the command stream or deliver stale feedback.
    if (this->goal_handle_ && !this->goal_result_available_) {
      on_lost_ack();
    }
    this->goal_handle_.reset();
  }

  NodeStatus on_cancelled() override {return NodeStatus::FAILURE;}

protected:
  virtual void on_lost_ack() {}
};

class CourseComputePath final : public CourseAction<nav2_behavior_tree::ComputePathToPoseAction>
{
public:
  CourseComputePath(const std::string & name, const BT::NodeConfiguration & config)
  : CourseAction(name, "compute_path_to_pose", config) {}

  static BT::PortsList providedPorts()
  {
    auto ports = nav2_behavior_tree::ComputePathToPoseAction::providedPorts();
    ports.insert(BT::OutputPort<Path::ConstSharedPtr>("route"));
    return ports;
  }

  NodeStatus on_success() override
  {
    const auto & result = result_.result;
    if (!result) {
      return NodeStatus::FAILURE;
    }
    // Alias the result's path instead of copying it into a staging port.
    setOutput("route", Path::ConstSharedPtr(result, &result->path));
    return NodeStatus::SUCCESS;
  }
};

class CourseFollowPath final : public CourseAction<nav2_behavior_tree::FollowPathAction>
{
public:
  CourseFollowPath(const std::string & name, const BT::NodeConfiguration & config)
  : CourseAction(name, "follow_path", config) {}

  bool acknowledged() const {return acknowledged_;}
  bool lostAcknowledgement() const {return lost_ack_;}

  bool hasLiveGoal() const
  {
    if (!goal_handle_ || future_goal_handle_ || goal_result_available_) {
      return false;
    }
    if (!controller_started_ && !feedback_) {
      return false;
    }
    const auto status = goal_handle_->get_status();
    return status == action_msgs::msg::GoalStatus::STATUS_ACCEPTED ||
           status == action_msgs::msg::GoalStatus::STATUS_EXECUTING;
  }

  void cancelUnconfirmedGoal()
  {
    // The request may have reached the controller even though no goal handle
    // arrived here. Without a handle we cannot recover normal cancellation
    // semantics or safely issue a new permit in this tree instance.
    lost_ack_ = true;
    try {
      action_client_->async_cancel_all_goals();
    } catch (const std::exception & e) {
      RCLCPP_ERROR(node_->get_logger(), "FollowPath cancel-all failed: %s", e.what());
    }
  }

  void on_tick() override
  {
    acknowledged_ = false;
    controller_started_ = false;
    feedback_.reset();
    nav2_behavior_tree::FollowPathAction::on_tick();
  }

  // A route is immutable for the life of a leg; do not copy it on every tick
  // to look for updates. Abort and plan a new leg if the known route changes.
  void on_wait_for_result(
    std::shared_ptr<const nav2_msgs::action::FollowPath::Feedback> feedback) override
  {
    acknowledged_ = true;
    // An ACK can be for a pending goal while an older goal still owns cmd_vel.
    // Goal-specific feedback confirms that this route has reached the control loop.
    controller_started_ = controller_started_ || static_cast<bool>(feedback);
  }

private:
  void on_lost_ack() override {cancelUnconfirmedGoal();}

  bool acknowledged_{false};
  bool controller_started_{false};
  bool lost_ack_{false};
};

class CourseMission final : public BT::ControlNode
{
public:
  CourseMission(const std::string & name, const BT::NodeConfiguration & config)
  : BT::ControlNode(name, config),
    node_(config.blackboard->get<rclcpp::Node::SharedPtr>("node")),
    tf_(config.blackboard->get<std::shared_ptr<tf2_ros::Buffer>>("tf_buffer")),
    map_group_(node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false))
  {
    // The unmanaged Humble BT client may not inherit use_sim_time. A change
    // goes through TimeSource's parameter event in its default callback group.
    if (!node_->get_parameter("use_sim_time").as_bool()) {
      auto base = node_->get_node_base_interface();
      map_executor_.add_callback_group(base->get_default_callback_group(), base);
      if (!node_->set_parameter(rclcpp::Parameter("use_sim_time", true)).successful) {
        throw std::runtime_error("CourseMission requires ROS simulation time");
      }
    }
    rclcpp::SubscriptionOptions options;
    options.callback_group = map_group_;
    map_sub_ = node_->create_subscription<OccupancyGrid>(
      "/map", rclcpp::QoS(1).reliable().transient_local(),
      [this](OccupancyGrid::ConstSharedPtr map) {
        observed_area_ = std::count_if(map->data.cbegin(), map->data.cend(),
            [](int value) {return value >= 0;}) * square(map->info.resolution);
        map_ = std::move(map);
        ++map_generation_;
      }, options);
    map_executor_.add_callback_group(map_group_, node_->get_node_base_interface());
    permit_pub_ = node_->create_publisher<std_msgs::msg::Bool>(
      "/t5/motion_permit", rclcpp::QoS(1).reliable().durability_volatile());
    tried_.reserve(kFrontierMemory);
  }

  static BT::PortsList providedPorts()
  {
    return {
      BT::InputPort<PoseStamped>("goal"), BT::OutputPort<PoseStamped>("target"),
      BT::OutputPort<std::string>("planner"), BT::InputPort<Path::ConstSharedPtr>("route"),
      BT::OutputPort<Path>("path"), BT::OutputPort<std::string>("goal_checker")};
  }

  void halt() override
  {
    clearLeg();
    original_.reset();
    tried_.clear();
    direct_failure_.reset();
    direct_choices_ = 0;
    frontier_choices_ = 0;
    probed_from_.reset();
    hint_.reset();
    data_missing_since_.reset();
    idle_since_.reset();
    settling_.reset();
    next_choice_at_ = 0.0;
    explore_first_ = false;
    resetStatus();
  }

private:
  enum class Phase {Choose, Probe, Plan, Follow};
  struct Robot {XY position; double angle; double stamp;};
  struct Failure {XY position; double time; std::uint64_t map_generation;};
  struct Settling {double since; double tf_stamp;};

  static bool fresh(double now, const builtin_interfaces::msg::Time & stamp, double max_age)
  {
    const double seconds = rclcpp::Time(stamp).seconds();
    return seconds > 0.0 && now - seconds <= max_age && seconds - now <= 0.6;
  }

  std::optional<Robot> robotPose(double now) const
  {
    try {
      const auto tf = tf_->lookupTransform(kMapFrame, kBaseFrame, tf2::TimePointZero);
      const auto p = xy(tf.transform.translation);
      const double angle = yaw(tf.transform.rotation);
      if (fresh(now, tf.header.stamp, 0.6) &&
        std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(angle))
      {
        return Robot{p, angle, rclcpp::Time(tf.header.stamp).seconds()};
      }
    } catch (const tf2::TransformException &) {
      // Missing TF is expected during cold startup.
    }
    return std::nullopt;
  }

  NodeStatus tick() override
  {
    if (childrenCount() != 2) {
      throw BT::RuntimeError("CourseMission needs one planner and one controller child");
    }
    auto * controller = dynamic_cast<CourseFollowPath *>(children_nodes_[1]);
    if (!controller) {
      throw BT::RuntimeError("CourseMission controller child must be CourseFollowPath");
    }
    if (controller->lostAcknowledgement()) {
      return fail("FollowPath acknowledgement lost; refusing to renew motion permits");
    }
    const auto incoming = getInput<PoseStamped>("goal");
    if (!incoming || incoming.value().header.frame_id != kMapFrame ||
      !std::isfinite(incoming.value().pose.position.x) ||
      !std::isfinite(incoming.value().pose.position.y) ||
      !std::isfinite(incoming.value().pose.position.z) ||
      !std::isfinite(yaw(incoming.value().pose.orientation)))
    {
      return fail("NavigateToPose requires a finite pose in map");
    }
    map_executor_.spin_some();
    const double now = node_->get_clock()->ros_time_is_active() ? node_->now().seconds() : 0.0;
    if (!original_ || incoming.value() != *original_ || now < last_tick_) {
      halt();
      original_ = incoming.value();
    }
    last_tick_ = now;
    setStatus(NodeStatus::RUNNING);

    const auto robot = now > 0.0 ? robotPose(now) : std::nullopt;
    if (!map_ || !robot || !fresh(now, map_->header.stamp, 6.0)) {
      return waitForData(now);
    }
    const Grid grid(*map_);
    if (!grid.valid()) {
      return waitForData(now);
    }
    if (data_missing_since_) {
      data_missing_since_.reset();
      idle_since_.reset();
    }

    const XY goal = xy(original_->pose.position);
    if (distanceSquared(robot->position, goal) <= square(kGoalXY) &&
      std::abs(std::remainder(robot->angle - yaw(original_->pose.orientation), kTau)) <= kGoalYaw &&
      grid.freeSegment(robot->position, goal))
    {
      if (!settling_) {
        clearLeg();
        settling_ = Settling{node_->now().seconds(), robot->stamp};
      } else if (now - robot->stamp > kSettleTfMaxAge || robot->stamp < settling_->tf_stamp) {
        settling_ = Settling{now, robot->stamp};
      } else if (now - settling_->since >= kGoalSettleTime &&
        robot->stamp - settling_->tf_stamp >= 0.20)
      {
        halt();
        return NodeStatus::SUCCESS;
      }
      return NodeStatus::RUNNING;
    }

    settling_.reset();
    switch (phase_) {
      case Phase::Choose: return choose(grid, *robot, goal, now);
      case Phase::Probe:
      case Phase::Plan: return plan(grid, *robot, now);
      case Phase::Follow: return follow(grid, *robot, now, *controller);
    }
    throw BT::RuntimeError("Invalid course phase");
  }

  NodeStatus fail(const char * reason)
  {
    RCLCPP_WARN(node_->get_logger(), "CourseMission: %s", reason);
    halt();
    return NodeStatus::FAILURE;
  }

  void revokePermit()
  {
    last_permit_at_.reset();
    permit_pub_->publish(std_msgs::msg::Bool{});
  }

  void clearLeg()
  {
    // Stop at the guard before waiting for the controller's cancellation.
    revokePermit();
    resetChildren();
    active_route_.reset();
    setOutput("path", Path{});
    phase_ = Phase::Choose;
  }

  NodeStatus waitForData(double now)
  {
    settling_.reset();
    if (phase_ != Phase::Choose) {
      clearLeg();
    }
    if (now > 0.0) {
      if (!data_missing_since_) {
        data_missing_since_ = now;
      } else if (now - *data_missing_since_ >= 20.0) {
        return fail("no fresh map and map-to-trunk transform");
      }
    }
    return NodeStatus::RUNNING;
  }

  void startPlan(const PoseStamped & target, bool frontier, Phase phase, double now)
  {
    target_ = target;
    frontier_ = frontier;
    setOutput("target", target_);
    setOutput("planner", std::string(phase == Phase::Probe ? "GridBased" : "KnownFree"));
    phase_ = phase;
    planning_since_ = now;
  }

  NodeStatus choose(const Grid & grid, Robot robot, XY goal, double now)
  {
    if (now < next_choice_at_) {
      return NodeStatus::RUNNING;
    }
    next_choice_at_ = now + 0.4;
    if (!idle_since_) {
      idle_since_ = now;
    } else if (now - *idle_since_ >= 42.0) {
      return fail("frontier retries produced no navigation progress");
    }
    const auto goal_cell = grid.cell(goal);
    const auto start = grid.cell(robot.position);
    const bool localized_in_free = start && grid.value(*start) == 0;
    const bool direct_due = !direct_failure_ ||
      distanceSquared(direct_failure_->position, robot.position) >= square(0.35) ||
      (map_generation_ != direct_failure_->map_generation && now - direct_failure_->time >= 2.0);
    if (localized_in_free && !explore_first_ && goal_cell && grid.value(*goal_cell) == 0 &&
      direct_due && direct_choices_ < kMaxDirectChoices)
    {
      ++direct_choices_;
      startPlan(*original_, false, Phase::Plan, now);
      return NodeStatus::RUNNING;
    }
    if (localized_in_free && goal_cell && grid.value(*goal_cell) <= 0 &&
      (!probed_from_ || distanceSquared(*probed_from_, robot.position) >= square(0.45)))
    {
      probed_from_ = robot.position;
      hint_.reset();
      startPlan(*original_, false, Phase::Probe, now);
      return NodeStatus::RUNNING;
    }

    tried_.erase(std::remove_if(tried_.begin(), tried_.end(), [this, now](const auto & attempt) {
      return now >= attempt.retry_after || observed_area_ - attempt.observed_area >= kObservedGrowth;
    }), tried_.end());
    const auto frontier = frontier_choices_ < kMaxFrontierChoices ?
      search_.choose(grid, robot.position, goal, hint_, tried_) : std::nullopt;
    explore_first_ = false;
    if (frontier) {
      ++frontier_choices_;
      PoseStamped target;
      target.header.frame_id = kMapFrame;
      target.pose.position.x = frontier->stance.x;
      target.pose.position.y = frontier->stance.y;
      target.pose.orientation = heading(std::atan2(
          frontier->edge.y - frontier->stance.y, frontier->edge.x - frontier->stance.x));
      startPlan(target, true, Phase::Plan, now);
      return NodeStatus::RUNNING;
    }
    const bool waiting_for_retry = frontier_choices_ < kMaxFrontierChoices && !tried_.empty();
    if (!waiting_for_retry && now - *idle_since_ >= 12.0) {
      return fail("no reachable untried frontier or exact route to goal");
    }
    return NodeStatus::RUNNING;
  }

  NodeStatus plan(const Grid & grid, Robot robot, double now)
  {
    const bool probe = phase_ == Phase::Probe;
    const auto status = now - planning_since_ < 8.0 ?
      children_nodes_[0]->executeTick() : NodeStatus::FAILURE;
    if (status == NodeStatus::RUNNING) {
      return status;
    }
    Path::ConstSharedPtr route;
    if (status == NodeStatus::SUCCESS) {
      getInput("route", route);
    }
    haltChild(0);
    if (probe) {
      // GridBased may route through unknown. Only its continuous known-free
      // prefix is used as a ranking hint; the probe never goes to FollowPath.
      if (route && route->header.frame_id == kMapFrame) {
        XY last = robot.position;
        for (const auto & pose : route->poses) {
          const XY next = xy(pose.pose.position);
          if (!grid.freeSegment(last, next)) {
            break;
          }
          last = next;
        }
        if (distanceSquared(last, robot.position) >= square(0.45)) {
          hint_ = last;
        }
      }
      phase_ = Phase::Choose;
      return NodeStatus::RUNNING;
    }

    double length = 0.0;
    if (!route || !certifyRoute(grid, *route, robot, 0, &length)) {
      finishLeg(robot, now);
      return NodeStatus::RUNNING;
    }
    RCLCPP_INFO(
      node_->get_logger(), "CourseMission: %s %.2f %.2f, route %.2f m",
      frontier_ ? "frontier" : "goal", target_.pose.position.x, target_.pose.position.y, length);
    active_route_ = std::move(route);
    setOutput("path", *active_route_);
    setOutput("goal_checker", std::string(frontier_ ? "frontier_goal_checker" : "course_goal_checker"));
    phase_ = Phase::Follow;
    path_index_ = 0;
    checked_generation_ = map_generation_;
    last_path_check_ = now;
    progress_anchor_ = robot;
    last_progress_at_ = now;
    follow_deadline_ = now + std::clamp(length / 0.05 + 12.0, 20.0, 180.0);
    return NodeStatus::RUNNING;
  }

  bool certifyRoute(
    const Grid & grid, const Path & path, Robot robot, std::size_t first,
    double * length = nullptr) const
  {
    if (path.header.frame_id != kMapFrame || first >= path.poses.size()) {
      return false;
    }
    const auto & end = path.poses.back().pose;
    const auto end_error = distanceSquared(xy(end.position), xy(target_.pose.position));
    const double end_angle_error = std::remainder(yaw(end.orientation) -
      yaw(target_.pose.orientation), kTau);
    if (!(end_error <= square(0.01)) ||
      !(std::abs(end_angle_error) <= 0.03) ||
      !grid.freeSegment(xy(end.position), xy(target_.pose.position)))
    {
      return false;
    }
    XY prev = robot.position;
    for (std::size_t i = first; i < path.poses.size(); ++i) {
      const XY position = xy(path.poses[i].pose.position);
      if (!grid.freeSegment(prev, position)) {
        return false;
      }
      if (length) {
        *length += std::sqrt(distanceSquared(prev, position));
      }
      prev = position;
    }
    return true;
  }

  NodeStatus follow(const Grid & grid, Robot robot, double now, CourseFollowPath & controller)
  {
    if (distanceSquared(robot.position, progress_anchor_.position) >= square(0.12) ||
      std::abs(std::remainder(robot.angle - progress_anchor_.angle, kTau)) >= 0.20)
    {
      progress_anchor_ = robot;
      last_progress_at_ = now;
      idle_since_ = now;
    }
    const auto & poses = active_route_->poses;
    if (checked_generation_ != map_generation_ || now - last_path_check_ >= kPermitPeriod) {
      // Look forward only locally; a close return leg around a wall is not a
      // shortcut to that part of the route. Re-certify the remaining suffix.
      double best = distanceSquared(robot.position, xy(poses[path_index_].pose.position));
      double looked = 0.0;
      for (std::size_t i = path_index_ + 1; i < poses.size(); ++i) {
        const XY p = xy(poses[i].pose.position);
        looked += std::sqrt(distanceSquared(xy(poses[i - 1].pose.position), p));
        if (looked > 0.85) {
          break;
        }
        const double d = distanceSquared(p, robot.position);
        if (d < best && grid.freeSegment(robot.position, p)) {
          best = d;
          path_index_ = i;
        }
      }
      if (!certifyRoute(grid, *active_route_, robot, path_index_)) {
        finishLeg(robot, now);
        return NodeStatus::RUNNING;
      }
      checked_generation_ = map_generation_;
      last_path_check_ = now;
    }
    if (now - last_progress_at_ >= 12.0 || now >= follow_deadline_) {
      finishLeg(robot, now);
      return NodeStatus::RUNNING;
    }
    const auto status = controller.executeTick();
    if (status == NodeStatus::FAILURE && !controller.acknowledged()) {
      revokePermit();
      controller.cancelUnconfirmedGoal();
      return fail("FollowPath failed before acknowledgement");
    }
    if (status != NodeStatus::RUNNING) {
      // Controller success refers to its path endpoint, not the Judge goal.
      // Check the original against a fresh TF on the next root tick.
      finishLeg(robot, now);
    } else if (!controller.hasLiveGoal()) {
      if (last_permit_at_) {
        revokePermit();
      }
    } else if (!last_permit_at_ || now - *last_permit_at_ >= kPermitPeriod) {
      std_msgs::msg::Bool permit;
      permit.data = true;
      permit_pub_->publish(permit);
      last_permit_at_ = now;
    }
    return NodeStatus::RUNNING;
  }

  void finishLeg(Robot robot, double now)
  {
    if (frontier_) {
      if (tried_.size() == kFrontierMemory) {
        tried_.erase(tried_.begin());
      }
      tried_.push_back({xy(target_.pose.position), now + kFrontierCooldown, observed_area_});
    } else {
      direct_failure_ = Failure{robot.position, now, map_generation_};
      explore_first_ = true;
    }
    clearLeg();
  }

  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  rclcpp::CallbackGroup::SharedPtr map_group_;
  rclcpp::executors::SingleThreadedExecutor map_executor_;
  rclcpp::Subscription<OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr permit_pub_;
  OccupancyGrid::ConstSharedPtr map_;
  std::uint64_t map_generation_{0};
  double observed_area_{0.0};
  FrontierSearch search_;

  Phase phase_{Phase::Choose};
  std::optional<PoseStamped> original_;
  PoseStamped target_;
  Path::ConstSharedPtr active_route_;
  std::vector<FrontierAttempt> tried_;
  std::optional<Failure> direct_failure_;
  std::optional<XY> probed_from_;
  std::optional<XY> hint_;
  std::optional<double> data_missing_since_;
  std::optional<double> idle_since_;
  std::optional<Settling> settling_;
  std::optional<double> last_permit_at_;
  int direct_choices_{0};
  int frontier_choices_{0};
  bool frontier_{false};
  bool explore_first_{false};
  std::size_t path_index_{0};
  std::uint64_t checked_generation_{0};
  Robot progress_anchor_{};
  double last_tick_{0.0};
  double next_choice_at_{0.0};
  double planning_since_{0.0};
  double last_path_check_{0.0};
  double last_progress_at_{0.0};
  double follow_deadline_{0.0};
};
}  // namespace

BT_REGISTER_NODES(factory)
{
  factory.registerNodeType<CourseMission>("CourseMission");
  factory.registerNodeType<CourseComputePath>("CourseComputePath");
  factory.registerNodeType<CourseFollowPath>("CourseFollowPath");
}
