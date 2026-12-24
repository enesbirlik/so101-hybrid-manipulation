// so101_bt_run: load a tree XML, tick it until it finishes, log every transition.
//
//   so101_bt_run [tree.xml] -set place_x_cm=22 -set place_y_cm=-8 [-set cube=3]
//                [-hz 20] [-groot-port 1667] [-log-dir ~/so101_data/bt]
//
// Without a tree path it runs trees/pick_place_classic.xml from the package share.
// Groot2 can attach to the running tree on -groot-port (0 turns it off); the .btlog file in
// -log-dir replays the run in Groot2 afterwards.
#include "so101_bt/ros_nodes.hpp"
#include "so101_bt/sort_nodes.hpp"

#include <behaviortree_cpp/loggers/bt_cout_logger.h>
#include <behaviortree_cpp/loggers/bt_file_logger_v2.h>
#include <behaviortree_cpp/loggers/groot2_publisher.h>

#include <ament_index_cpp/get_package_share_directory.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{

// rclcpp's own handler shuts the context down at once, which races with the cancel that has to stop the arm.
std::atomic<bool> g_interrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void on_signal(int) {g_interrupted = true;}

struct Options
{
  std::string tree;
  std::map<std::string, std::string> sets;
  double hz = 20.0;
  unsigned groot_port = 1667;
  std::string log_dir;
};

std::string home_path(const std::string & rel)
{
  const char * home = std::getenv("HOME");
  return home ? std::string(home) + "/" + rel : rel;
}

bool parse(const std::vector<std::string> & args, Options & o)
{
  o.log_dir = home_path("so101_data/bt");
  for (size_t i = 1; i < args.size(); ++i) {
    const auto & a = args[i];
    auto next = [&]() -> std::string {
        if (i + 1 >= args.size()) {
          throw std::runtime_error(a + " needs a value");
        }
        return args[++i];
      };
    if (a == "-set") {
      const auto kv = next();
      const auto eq = kv.find('=');
      if (eq == std::string::npos) {
        throw std::runtime_error("-set expects key=value, got " + kv);
      }
      o.sets[kv.substr(0, eq)] = kv.substr(eq + 1);
    } else if (a == "-hz") {
      o.hz = std::stod(next());
    } else if (a == "-groot-port") {
      o.groot_port = static_cast<unsigned>(std::stoul(next()));
    } else if (a == "-log-dir") {
      o.log_dir = next();
    } else if (a == "-h" || a == "--help") {
      return false;
    } else if (!a.empty() && a[0] == '-') {
      throw std::runtime_error("unknown option " + a);
    } else {
      o.tree = a;
    }
  }
  if (o.tree.empty()) {
    o.tree = ament_index_cpp::get_package_share_directory("so101_bt") + "/trees/pick_place_classic.xml";
  }
  return true;
}

std::string stamp()
{
  const auto t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&t));
  return buf;
}

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  std::signal(SIGHUP, on_signal);                // the terminal was closed, or the ssh connection broke
  const auto args = rclcpp::remove_ros_arguments(argc, argv);
  Options opt;
  try {
    if (!parse(args, opt)) {
      std::cout << "usage: so101_bt_run [tree.xml] -set key=value ... [-hz 20] [-groot-port 1667] "
        "[-log-dir DIR]\n";
      rclcpp::shutdown();
      return 0;
    }
  } catch (const std::exception & e) {
    std::cerr << "so101_bt_run: " << e.what() << "\n";
    rclcpp::shutdown();
    return 2;
  }

  auto node = rclcpp::Node::make_shared("so101_bt");
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);

  BT::BehaviorTreeFactory factory;
  so101_bt::registerNodes(factory, node);
  so101_bt::registerSortNodes(factory, node);
  BT::Tree tree;
  try {
    tree = factory.createTreeFromFile(opt.tree);
  } catch (const std::exception & e) {
    RCLCPP_FATAL(node->get_logger(), "cannot load %s: %s", opt.tree.c_str(), e.what());
    rclcpp::shutdown();
    return 2;
  }
  for (const auto & [k, v] : opt.sets) {
    tree.rootBlackboard()->set(k, v);
  }

  BT::StdCoutLogger cout_logger(tree);
  std::unique_ptr<BT::Groot2Publisher> groot;
  if (opt.groot_port > 0) {
    groot = std::make_unique<BT::Groot2Publisher>(tree, opt.groot_port);
  }
  fs::create_directories(opt.log_dir);
  const auto log_file = opt.log_dir + "/" + stamp() + ".btlog";
  BT::FileLogger2 file_logger(tree, log_file);
  RCLCPP_INFO(node->get_logger(), "tree %s, log %s", opt.tree.c_str(), log_file.c_str());

  const auto period = std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::duration<double>(1.0 / opt.hz));
  auto status = BT::NodeStatus::RUNNING;
  const auto t0 = node->now();
  while (!g_interrupted && rclcpp::ok() && (status == BT::NodeStatus::RUNNING || status == BT::NodeStatus::IDLE)) {
    status = tree.tickOnce();
    exec.spin_some();
    if (status == BT::NodeStatus::RUNNING) {
      tree.sleep(period);
    }
  }
  if (status == BT::NodeStatus::RUNNING) {
    // Ctrl-C, kill or a closed terminal: halt the tree, which cancels running goals. Spin on: a goal the server has not answered yet is
    // canceled when it is accepted, and the server's answers show that the cancel arrived.
    RCLCPP_WARN(node->get_logger(), "interrupted, halting the tree");
    tree.haltTree();
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < end) {
      exec.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
  const double secs = (node->now() - t0).seconds();
  std::cout << "so101_bt_run: " << BT::toStr(status) << " after " << secs << " s\n";
  rclcpp::shutdown();
  return status == BT::NodeStatus::SUCCESS ? 0 : 1;
}
