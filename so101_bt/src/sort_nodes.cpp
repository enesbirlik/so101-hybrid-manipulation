#include "so101_bt/sort_nodes.hpp"

namespace so101_bt
{

BT::NodeStatus LookTable::onResult(const Result & result)
{
  setOutput("message", result.message);
  if (!result.success) {
    RCLCPP_WARN(logger(), "[%s] %s", name().c_str(), result.message.c_str());
    return BT::NodeStatus::FAILURE;
  }
  setOutput("object_id", result.object_id);
  setOutput("class_id", result.class_id);
  setOutput("table_clear", result.table_clear);
  setOutput("holding", result.holding);
  RCLCPP_INFO(logger(), "[%s] %s", name().c_str(), result.message.c_str());
  return BT::NodeStatus::SUCCESS;
}

bool PickObject::setGoal(Goal & goal)
{
  auto id = getInput<std::string>("object_id");
  if (!id || id->empty()) {
    RCLCPP_ERROR(logger(), "[%s] no object_id", name().c_str());
    return false;
  }
  goal.object_id = *id;
  return true;
}

BT::NodeStatus PickObject::onResult(const Result & result)
{
  setOutput("message", result.message);
  setOutput("outcome", result.outcome);
  setOutput("label", result.label);
  RCLCPP_INFO(logger(), "[%s] %s: %s", name().c_str(), result.outcome.c_str(), result.message.c_str());
  return result.success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

bool PlaceObject::setGoal(Goal & goal)
{
  getInput("zone", goal.zone);
  return true;
}

BT::NodeStatus PlaceObject::onResult(const Result & result)
{
  setOutput("message", result.message);
  setOutput("outcome", result.outcome);
  setOutput("dropped", result.dropped);
  RCLCPP_INFO(logger(), "[%s] %s: %s", name().c_str(), result.outcome.c_str(), result.message.c_str());
  return result.success ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
}

CallTrigger::CallTrigger(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
: BT::StatefulActionNode(name, config), node_(std::move(node))
{
}

BT::NodeStatus CallTrigger::onStart()
{
  pending_.reset();
  std::string service;
  if (!getInput("service", service) || service.empty()) {
    RCLCPP_ERROR(node_->get_logger(), "[%s] no service", name().c_str());
    return BT::NodeStatus::FAILURE;
  }
  if (!client_ || client_->get_service_name() != service) {
    client_ = node_->create_client<Trigger>(service);
  }
  if (!client_->wait_for_service(std::chrono::seconds(3))) {
    RCLCPP_ERROR(node_->get_logger(), "[%s] %s not available", name().c_str(), service.c_str());
    return BT::NodeStatus::FAILURE;
  }
  double timeout_s = 15.0;
  getInput("timeout_s", timeout_s);
  deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout_s);
  pending_.emplace(client_->async_send_request(std::make_shared<Trigger::Request>()));
  return BT::NodeStatus::RUNNING;
}

BT::NodeStatus CallTrigger::onRunning()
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
  const auto answer = pending_->future.get();
  pending_.reset();
  setOutput("message", answer->message);
  if (!answer->success) {
    RCLCPP_ERROR(node_->get_logger(), "[%s] %s", name().c_str(), answer->message.c_str());
    return BT::NodeStatus::FAILURE;
  }
  RCLCPP_INFO(node_->get_logger(), "[%s] %s", name().c_str(), answer->message.c_str());
  return BT::NodeStatus::SUCCESS;
}

void registerSortNodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node)
{
  factory.registerNodeType<LookTable>("LookTable", node);
  factory.registerNodeType<PickObject>("PickObject", node);
  factory.registerNodeType<PlaceObject>("PlaceObject", node);
  factory.registerNodeType<CallTrigger>("CallTrigger", node);
}

}  // namespace so101_bt
