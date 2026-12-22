#include "so101_bt/ros_nodes.hpp"

#include <behaviortree_cpp/contrib/json.hpp>

#include <cmath>
#include <limits>

namespace so101_bt
{

// ---- PickCube -------------------------------------------------------------------------------

bool PickCube::setGoal(Goal & goal)
{
  auto id = getInput<std::string>("cube_id");
  if (!id || id->empty()) {
    RCLCPP_ERROR(logger(), "[%s] no cube_id", name().c_str());
    return false;
  }
  goal.cube_id = *id;
  goal.hover_only = false;
  RCLCPP_INFO(logger(), "[%s] picking %s", name().c_str(), goal.cube_id.c_str());
  return true;
}

BT::NodeStatus PickCube::onResult(const Result & result)
{
  setOutput("message", result.message);
  setOutput("failed_phase", result.failed_phase);
  if (!result.success) {
    RCLCPP_WARN(logger(), "[%s] failed in %s: %s", name().c_str(), result.failed_phase.c_str(),
                result.message.c_str());
    return BT::NodeStatus::FAILURE;
  }
  RCLCPP_INFO(logger(), "[%s] holding, gripper %.1f deg", name().c_str(), result.held_angle_deg);
  return BT::NodeStatus::SUCCESS;
}

// ---- PlaceCube ------------------------------------------------------------------------------

bool PlaceCube::setGoal(Goal & goal)
{
  std::string on_cube;
  getInput("on_cube_id", on_cube);
  goal.on_cube_id = on_cube;
  goal.yaw_deg = std::numeric_limits<double>::quiet_NaN();
  if (on_cube.empty()) {
    auto x = getInput<double>("x_cm");
    auto y = getInput<double>("y_cm");
    if (!x || !y) {
      RCLCPP_ERROR(logger(), "[%s] needs x_cm and y_cm (or on_cube_id)", name().c_str());
      return false;
    }
    goal.x = *x / 100.0;
    goal.y = *y / 100.0;
    RCLCPP_INFO(logger(), "[%s] placing at (%.1f, %.1f) cm", name().c_str(), *x, *y);
  } else {
    RCLCPP_INFO(logger(), "[%s] stacking on %s", name().c_str(), on_cube.c_str());
  }
  return true;
}

BT::NodeStatus PlaceCube::onResult(const Result & result)
{
  setOutput("message", result.message);
  setOutput("failed_phase", result.failed_phase);
  setOutput("dropped", !result.success && result.message.rfind("dropped ", 0) == 0);
  if (!result.success) {
    RCLCPP_WARN(logger(), "[%s] failed in %s: %s", name().c_str(), result.failed_phase.c_str(),
                result.message.c_str());
    return BT::NodeStatus::FAILURE;
  }
  return BT::NodeStatus::SUCCESS;
}

// ---- Overview -------------------------------------------------------------------------------

Overview::Overview(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
: BT::StatefulActionNode(name, config), node_(std::move(node))
{
  client_ = node_->create_client<Trigger>("/cube_pick_place/overview");
}

Overview::Choice Overview::choose(const std::string & json_message, const std::string & prefer)
{
  Choice c;
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json_message);
  } catch (const std::exception & e) {
    c.error = std::string("bad JSON from overview: ") + e.what();
    return c;
  }
  if (j.contains("error")) {
    c.error = j["error"].get<std::string>();
  }
  const auto cubes = j.value("cubes", nlohmann::json::array());
  c.count = static_cast<int>(cubes.size());
  std::string first_stable, first_any;
  for (const auto & cube : cubes) {
    const auto id = cube.value("id", std::string());
    if (id.empty()) {
      continue;
    }
    if (!prefer.empty() && (id == prefer || id == "cube_" + prefer)) {
      c.cube_id = id;
      break;
    }
    if (first_any.empty()) {
      first_any = id;
    }
    if (first_stable.empty() && cube.value("stable", false)) {
      first_stable = id;
    }
  }
  if (c.cube_id.empty()) {
    c.cube_id = first_stable.empty() ? first_any : first_stable;
  }
  c.ok = !c.cube_id.empty();
  if (!c.ok && c.error.empty()) {
    c.error = "no cube seen";
  }
  return c;
}

BT::NodeStatus Overview::onStart()
{
  pending_.reset();
  if (!client_->wait_for_service(std::chrono::seconds(3))) {
    RCLCPP_ERROR(node_->get_logger(), "[%s] /cube_pick_place/overview not available", name().c_str());
    return BT::NodeStatus::FAILURE;
  }
  double timeout_s = 30.0;
  getInput("timeout_s", timeout_s);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout_s);
  pending_.emplace(client_->async_send_request(std::make_shared<Trigger::Request>()));
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus Overview::onRunning()
{
  if (pending_->future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
    if (node_->now() > deadline_) {
      RCLCPP_ERROR(node_->get_logger(), "[%s] timeout", name().c_str());
      client_->remove_pending_request(pending_->request_id);
      pending_.reset();
      return BT::NodeStatus::FAILURE;
    }
    return BT::NodeStatus::RUNNING;
  }
  const auto resp = pending_->future.get();
  pending_.reset();
  setOutput("cubes_json", resp->message);
  std::string prefer;
  getInput("prefer", prefer);
  const auto c = choose(resp->message, prefer);
  setOutput("cube_count", c.count);
  if (!resp->success || !c.ok) {
    RCLCPP_WARN(node_->get_logger(), "[%s] %s", name().c_str(), c.error.c_str());
    return BT::NodeStatus::FAILURE;
  }
  setOutput("cube_id", c.cube_id);
  RCLCPP_INFO(node_->get_logger(), "[%s] %d cubes, working on %s", name().c_str(), c.count,
              c.cube_id.c_str());
  return BT::NodeStatus::SUCCESS;
}

// ---- registration ---------------------------------------------------------------------------

void registerNodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node)
{
  factory.registerNodeType<Overview>("Overview", node);
  factory.registerNodeType<PickCube>("PickCube", node);
  factory.registerNodeType<PlaceCube>("PlaceCube", node);
}

}  // namespace so101_bt
