// Local Gazebo Classic evaluator; not built into the participant image.
#ifdef T5_CONTACT_WORLD_PLUGIN
#include <gazebo/common/Console.hh>
#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/Collision.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/PhysicsEngine.hh>
#include <gazebo/physics/World.hh>

#include <fstream>
#include <unordered_map>
#else
#include <gazebo/gazebo_client.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/transport/transport.hh>

#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
#ifndef T5_CONTACT_WORLD_PLUGIN
volatile std::sig_atomic_t stopping = 0;
void stop(int) { stopping = 1; }
#endif

using Pair = std::pair<std::string, std::string>;
using PairView = std::pair<std::string_view, std::string_view>;
struct PairLess {
  using is_transparent = void;
  bool operator()(PairView a, PairView b) const { return a < b; }
};

constexpr std::int64_t step_ns = 1000000;  // Public course physics max_step_size = 0.001 s.

enum class Body { neither, first, second };

Body scored_body(std::string_view a, std::string_view b) {
  const bool a_robot = a.rfind("go1::", 0) == 0;
  const bool b_robot = b.rfind("go1::", 0) == 0;
  if (a_robot == b_robot) return Body::neither;
  const auto part = a_robot ? a : b;
  const auto other = a_robot ? b : a;
  const bool floor = other.rfind("ground_plane::", 0) == 0 || other.rfind("floor::", 0) == 0;
  if (floor && part.find("_foot::") != std::string_view::npos) return Body::neither;
  return a_robot ? Body::first : Body::second;
}

void add_wrench(double & total, double x, double y, double z) {
  if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
    total += std::hypot(x, y, z);
  }
}

struct Span {
  std::int64_t seen_frame = 0;
  std::int64_t qualifying_frame = 0;
  std::int64_t qualifying_ns = 0;
  std::int64_t start = 0;
  double force = 0;
  bool reported = false;
};

class Scorer {
 public:
  explicit Scorer(std::ostream & output) : output(output) {}

  bool begin(std::int64_t now) {
    const auto dt = now - last;
    if (frames != 0 && dt == 0) return false;  // A duplicate is not another physics step.
    contiguous = frames != 0 && dt == step_ns;
    if (frames == 0) {
      first = now;
    } else if (!contiguous) {
      // An off-grid step or time rewind also invalidates continuous coverage.
      missed_steps += dt > step_ns ? (dt - 1) / step_ns : 1;
    }
    ++frames;
    last = now;
    return true;
  }

  double & force(std::string_view a, std::string_view b) {
    const auto key = a < b ? PairView{a, b} : PairView{b, a};
    auto it = pairs.lower_bound(key);
    if (it == pairs.end() || key < PairView(it->first)) {
      it = pairs.emplace_hint(it, Pair{key}, Span{});
    }
    auto & span = it->second;
    if (span.seen_frame != frames) {
      current.push_back(&*it);
      span.seen_frame = frames;
      span.force = 0.0;
    }
    return span.force;
  }

  void finish() {
    reported.erase(std::remove_if(reported.begin(), reported.end(), [this](auto * entry) {
      auto & [pair, span] = *entry;
      if (contiguous && span.seen_frame == frames && span.force >= 5.0) return false;
      output << "contact_end start_ns=" << span.start << " end_ns=" << span.qualifying_ns
             << " pair=" << pair.first << ' ' << pair.second << std::endl;
      span.reported = false;
      return true;
    }), reported.end());
    for (auto * entry : current) {
      auto & [pair, span] = *entry;
      if (span.force < 5.0) continue;
      if (!contiguous || span.qualifying_frame != frames - 1) {
        span.start = last;
        span.reported = false;
      }
      span.qualifying_frame = frames;
      span.qualifying_ns = last;
      if (!span.reported && last - span.start >= 20000000) {
        span.reported = true;
        reported.push_back(entry);
        ++violations;
        output << "contact start_ns=" << span.start << " confirmed_ns=" << last
               << " force_N=" << span.force << " pair=" << pair.first << ' ' << pair.second
               << std::endl;
      }
    }
    current.clear();
  }

#ifndef T5_CONTACT_WORLD_PLUGIN
  void update(ConstContactsPtr & msg) {
    if (!begin(1000000000LL * msg->time().sec() + msg->time().nsec())) return;
    for (const auto & contact : msg->contact()) {
      const auto & a = contact.collision1();
      const auto & b = contact.collision2();
      const auto body = scored_body(a, b);
      if (body == Body::neither) continue;
      auto & total = force(a, b);
      for (const auto & wrench : contact.wrench()) {
        const auto & f = (body == Body::first ? wrench.body_1_wrench() : wrench.body_2_wrench()).force();
        add_wrench(total, f.x(), f.y(), f.z());
      }
    }
    finish();
  }
#endif

  void report() const {
    output << "physics_frames=" << frames << " missed_steps=" << missed_steps
           << " first_ns=" << first << " last_ns=" << last
           << " violations=" << violations << " span_ends=1" << std::endl;
  }

  bool empty() const { return frames == 0; }

 private:
  std::ostream & output;
  std::int64_t frames = 0;
  std::int64_t missed_steps = 0;
  std::int64_t first = 0;
  std::int64_t last = 0;
  std::int64_t violations = 0;
  bool contiguous = false;
  std::map<Pair, Span, PairLess> pairs;
  std::vector<decltype(pairs)::value_type *> current;
  std::vector<decltype(pairs)::value_type *> reported;
};

#ifdef T5_CONTACT_WORLD_PLUGIN
class ContactWorldPlugin final : public gazebo::WorldPlugin {
 public:
  ~ContactWorldPlugin() override {
    connection.reset();
    if (contacts) {
      contacts->SetNeverDropContacts(previous_never_drop);
      scorer.report();
    }
  }

  void Load(gazebo::physics::WorldPtr plugin_world, sdf::ElementPtr sdf) override {
    const auto path = sdf && sdf->HasElement("log_path") ? sdf->Get<std::string>("log_path") : "";
    if (path.empty()) {
      gzerr << "T5 contact probe requires an evaluator-only <log_path>\n";
      return;
    }
    log.open(path);
    if (!log) {
      gzerr << "T5 contact probe could not open <log_path>: " << path << '\n';
      return;
    }

    // World::Fini unloads world plugins before destroying the physics engine.
    world = plugin_world.get();
    contacts = world->Physics()->GetContactManager();
    previous_never_drop = contacts->NeverDropContacts();
    contacts->SetNeverDropContacts(true);
    connection = gazebo::event::Events::ConnectWorldUpdateEnd([this] { update(); });
  }

 private:
  const std::string & name(const gazebo::physics::Collision & collision) {
    // GetScopedName returns an owning string. Cache it once per collision in the fixed course.
    const auto [it, inserted] = names.try_emplace(collision.GetId());
    if (inserted) it->second = collision.GetScopedName();
    return it->second;
  }

  void update() {
    // ODE finishes wrench feedback before PublishContacts and world update end. Its contact
    // stamps and the published batch stamp both use this same World::SimTime().
    if (!world->PhysicsEnabled()) return;
    const auto stamp = world->SimTime();
    const std::int64_t now = 1000000000LL * stamp.sec + stamp.nsec;
    if (!scorer.begin(now)) return;
    const auto count = contacts->GetContactCount();
    for (unsigned int i = 0; i < count; ++i) {
      const auto * contact = contacts->GetContact(i);
      if (contact->count == 0) continue;
      const auto & a = name(*contact->collision1);
      const auto & b = name(*contact->collision2);
      const auto body = scored_body(a, b);
      if (body == Body::neither) continue;
      auto & total = scorer.force(a, b);
      for (int j = 0; j < contact->count; ++j) {
        const auto & wrench = contact->wrench[j];
        const auto & f = body == Body::first ? wrench.body1Force : wrench.body2Force;
        add_wrench(total, f.X(), f.Y(), f.Z());
      }
    }
    scorer.finish();
    if (now < last_report || now - last_report >= report_period_ns) {
      scorer.report();
      last_report = now;
    }
  }

  static constexpr std::int64_t report_period_ns = 500000000;
  std::ofstream log;
  Scorer scorer{log};
  std::unordered_map<std::uint32_t, std::string> names;
  gazebo::physics::World * world = nullptr;
  gazebo::physics::ContactManager * contacts = nullptr;
  gazebo::event::ConnectionPtr connection;
  std::int64_t last_report = -report_period_ns;
  bool previous_never_drop = false;
};
#endif
}  // namespace

#ifdef T5_CONTACT_WORLD_PLUGIN
GZ_REGISTER_WORLD_PLUGIN(ContactWorldPlugin)
#else

int main(int argc, char ** argv) {
  if (argc != 2) {
    std::cerr << "Usage: contact_probe WORLD\n";
    return 2;
  }
  gazebo::client::setup();
  std::signal(SIGINT, stop);
  std::signal(SIGTERM, stop);
  auto node = gazebo::transport::NodePtr(new gazebo::transport::Node());
  node->Init(argv[1]);
  Scorer scorer(std::cout);
  auto sub = node->Subscribe("~/physics/contacts", &Scorer::update, &scorer);
  while (!stopping) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  sub.reset();
  node.reset();
  gazebo::client::shutdown();
  scorer.report();
  return scorer.empty() ? 1 : 0;
}
#endif
