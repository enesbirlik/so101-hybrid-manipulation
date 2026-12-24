// BehaviorTree.CPP leaf nodes that call the SO-101 skills over ROS 2.
//
// Threading model: the runner ticks the tree and spins the ROS node in the same thread
// (tick, spin_some, sleep). Action and service callbacks therefore run between ticks and can
// write plain members without locks. A leaf never blocks: it sends its request in onStart()
// and returns RUNNING until the answer has arrived.
#pragma once

#include <behaviortree_cpp/action_node.h>
#include <behaviortree_cpp/bt_factory.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <so101_manipulation_interfaces/action/pick_cube.hpp>
#include <so101_manipulation_interfaces/action/place_cube.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace so101_bt
{

// Base for a leaf that runs one ROS 2 action goal. Subclasses fill the goal from the input ports
// and turn the result into SUCCESS or FAILURE. Halting the node (a parent gave up on it, or a
// timeout) cancels the goal on the server. Every tick with a running goal publishes the goal's id on
// /goal_heartbeat, so that a server can tell when its client has died (so101_manipulation/sort_node.py does).
template <class ActionT>
class RosActionNode : public BT::StatefulActionNode
{
public:
  using Goal = typename ActionT::Goal;
  using Result = typename ActionT::Result;
  using GoalHandle = rclcpp_action::ClientGoalHandle<ActionT>;

  RosActionNode(const std::string & name, const BT::NodeConfig & config,
                rclcpp::Node::SharedPtr node, const std::string & action_name)
  : BT::StatefulActionNode(name, config), node_(std::move(node)), action_name_(action_name)
  {
    client_ = rclcpp_action::create_client<ActionT>(node_, action_name_);
    heartbeat_ = node_->create_publisher<std_msgs::msg::String>("/goal_heartbeat", 10);
  }

  // Ports every action leaf has; subclasses add theirs with providedBasicPorts().
  static BT::PortsList providedBasicPorts(BT::PortsList extra)
  {
    extra.insert(BT::InputPort<double>("timeout_s", 120.0, "give up (and cancel the goal) after this"));
    extra.insert(BT::OutputPort<std::string>("message", "the server's result message"));
    return extra;
  }

protected:
  virtual bool setGoal(Goal & goal) = 0;                      // false: bad inputs, node fails
  virtual BT::NodeStatus onResult(const Result & result) = 0;

  rclcpp::Logger logger() const {return node_->get_logger();}

  BT::NodeStatus onStart() override
  {
    reset();
    if (!client_->wait_for_action_server(std::chrono::seconds(3))) {
      RCLCPP_ERROR(logger(), "[%s] action server %s not available", name().c_str(), action_name_.c_str());
      return BT::NodeStatus::FAILURE;
    }
    Goal goal;
    if (!setGoal(goal)) {
      return BT::NodeStatus::FAILURE;
    }
    double timeout_s = 120.0;
    getInput("timeout_s", timeout_s);
    deadline_ = node_->now() + rclcpp::Duration::from_seconds(timeout_s);

    typename rclcpp_action::Client<ActionT>::SendGoalOptions opts;
    opts.goal_response_callback = [this](typename GoalHandle::SharedPtr handle) {
        if (handle) {
          handle_ = handle;
          if (halted_) {
            client_->async_cancel_goal(handle);   // halted before the server had answered
          }
        } else {
          rejected_ = true;
        }
      };
    opts.result_callback = [this](const typename GoalHandle::WrappedResult & wrapped) {
        code_ = wrapped.code;
        result_ = wrapped.result;
      };
    client_->async_send_goal(goal, opts);
    return BT::NodeStatus::RUNNING;
  }

  BT::NodeStatus onRunning() override
  {
    if (rejected_) {
      RCLCPP_ERROR(logger(), "[%s] goal rejected by %s", name().c_str(), action_name_.c_str());
      return BT::NodeStatus::FAILURE;
    }
    if (result_) {
      if (code_ != rclcpp_action::ResultCode::SUCCEEDED) {
        RCLCPP_ERROR(logger(), "[%s] goal ended without success (code %d)", name().c_str(),
                     static_cast<int>(code_));
        return BT::NodeStatus::FAILURE;
      }
      return onResult(**result_);
    }
    if (node_->now() > deadline_) {
      RCLCPP_ERROR(logger(), "[%s] timeout, cancelling the goal", name().c_str());
      cancel();
      return BT::NodeStatus::FAILURE;
    }
    if (handle_) {
      std_msgs::msg::String beat;
      for (const auto byte : handle_->get_goal_id()) {
        char hex[3];
        std::snprintf(hex, sizeof(hex), "%02x", static_cast<unsigned>(byte));
        beat.data += hex;
      }
      heartbeat_->publish(beat);
    }
    return BT::NodeStatus::RUNNING;
  }

  void onHalted() override
  {
    RCLCPP_WARN(logger(), "[%s] halted, cancelling the goal", name().c_str());
    cancel();
  }

private:
  void reset()
  {
    handle_.reset();
    result_.reset();
    rejected_ = false;
    halted_ = false;
    code_ = rclcpp_action::ResultCode::UNKNOWN;
  }

  void cancel()
  {
    halted_ = true;
    if (result_ || rejected_) {
      return;
    }
    if (handle_) {
      client_->async_cancel_goal(handle_);
    } else {
      // No answer yet, or it was lost: the goal may be running all the same. These servers run one goal at a time.
      client_->async_cancel_all_goals();
    }
  }

  rclcpp::Node::SharedPtr node_;
  std::string action_name_;
  typename rclcpp_action::Client<ActionT>::SharedPtr client_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr heartbeat_;
  typename GoalHandle::SharedPtr handle_;
  std::optional<std::shared_ptr<Result>> result_;
  bool rejected_ = false;
  bool halted_ = false;
  rclcpp_action::ResultCode code_ = rclcpp_action::ResultCode::UNKNOWN;
  rclcpp::Time deadline_;
};

// <PickCube cube_id="{cube_id}"/>: grasp a cube with the classical pipeline (/pick_cube).
class PickCube : public RosActionNode<so101_manipulation_interfaces::action::PickCube>
{
public:
  PickCube(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
  : RosActionNode(name, config, std::move(node), "/pick_cube") {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
        BT::InputPort<std::string>("cube_id", "cube to grasp: cube_<k>, <k> or K<k>"),
        BT::OutputPort<std::string>("failed_phase", "phase that failed, empty on success"),
      });
  }

protected:
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onResult(const Result & result) override;
};

// <PlaceCube x_cm="22" y_cm="-8"/> or <PlaceCube on_cube_id="cube_3"/>: put the held cube down.
class PlaceCube : public RosActionNode<so101_manipulation_interfaces::action::PlaceCube>
{
public:
  PlaceCube(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
  : RosActionNode(name, config, std::move(node), "/place_cube") {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
        BT::InputPort<double>("x_cm", 0.0, "target x in base_link [cm]"),
        BT::InputPort<double>("y_cm", 0.0, "target y in base_link [cm]"),
        BT::InputPort<std::string>("on_cube_id", "", "stack on this cube instead"),
        BT::OutputPort<std::string>("failed_phase", "phase that failed, empty on success"),
        BT::OutputPort<bool>("dropped", "the cube fell out of the jaws on the way: pick it again"),
      });
  }

protected:
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onResult(const Result & result) override;
};

// <Overview cube_id="{cube_id}" cube_count="{n}"/>: move to the overview pose(s) and look
// (/cube_pick_place/overview). Picks the cube to work on: `prefer` if it was seen, else the first
// stable one. FAILURE when no cube was seen.
class Overview : public BT::StatefulActionNode
{
public:
  Overview(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node);

  static BT::PortsList providedPorts()
  {
    return {
      BT::InputPort<std::string>("prefer", "", "cube id to choose when it is seen"),
      BT::InputPort<double>("timeout_s", 30.0, "give up after this"),
      BT::OutputPort<std::string>("cube_id", "chosen cube"),
      BT::OutputPort<int>("cube_count", "cubes seen"),
      BT::OutputPort<std::string>("cubes_json", "everything the overview saw (JSON)"),
    };
  }

  // Exposed for the unit test: choose a cube from the service's JSON answer.
  struct Choice
  {
    bool ok = false;
    std::string cube_id;
    int count = 0;
    std::string error;
  };
  static Choice choose(const std::string & json_message, const std::string & prefer);

protected:
  BT::NodeStatus onStart() override;
  BT::NodeStatus onRunning() override;
  void onHalted() override {pending_.reset();}

private:
  using Trigger = std_srvs::srv::Trigger;
  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<Trigger>::SharedPtr client_;
  std::optional<rclcpp::Client<Trigger>::FutureAndRequestId> pending_;
  rclcpp::Time deadline_;
};

// Registers every leaf above with the factory, bound to one ROS node.
void registerNodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node);

}  // namespace so101_bt
