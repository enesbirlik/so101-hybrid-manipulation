// Leaves of the sorting tree (trees/sort_table.xml): the three actions of so101_manipulation's table_sort node
// and a std_srvs/Trigger call.
#pragma once

#include "so101_bt/ros_nodes.hpp"

#include <so101_manipulation_interfaces/action/look_table.hpp>
#include <so101_manipulation_interfaces/action/pick_object.hpp>
#include <so101_manipulation_interfaces/action/place_object.hpp>

namespace so101_bt
{

// <LookTable object_id="{id}" table_clear="{clear}" holding="{holding}"/>: clear the view, look, choose the next object.
class LookTable : public RosActionNode<so101_manipulation_interfaces::action::LookTable>
{
public:
  LookTable(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
  : RosActionNode(name, config, std::move(node), "/table_sort/look") {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
        BT::OutputPort<std::string>("object_id", "what to pick next"),
        BT::OutputPort<std::string>("class_id", "cube or sock"),
        BT::OutputPort<bool>("table_clear", "nothing left to sort"),
        BT::OutputPort<bool>("holding", "something is still in the jaws"),
      });
  }

protected:
  bool setGoal(Goal &) override {return true;}
  BT::NodeStatus onResult(const Result & result) override;
};

// <PickObject object_id="{id}"/>: pick it, feel what it is, lift it.
class PickObject : public RosActionNode<so101_manipulation_interfaces::action::PickObject>
{
public:
  PickObject(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
  : RosActionNode(name, config, std::move(node), "/table_sort/pick") {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
        BT::InputPort<std::string>("object_id", "track id from /table_objects"),
        BT::OutputPort<std::string>("outcome", "held, miss, contact, lost_in_lift, unreachable, ..."),
        BT::OutputPort<std::string>("label", "what it felt like: cube or sock"),
      });
  }

protected:
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onResult(const Result & result) override;
};

// <PlaceObject/>: carry the held object to a free point of its zone and let go.
class PlaceObject : public RosActionNode<so101_manipulation_interfaces::action::PlaceObject>
{
public:
  PlaceObject(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node)
  : RosActionNode(name, config, std::move(node), "/table_sort/place") {}

  static BT::PortsList providedPorts()
  {
    return providedBasicPorts({
        BT::InputPort<std::string>("zone", "", "cube or sock; empty: by what it felt like"),
        BT::OutputPort<std::string>("outcome", "sorted, dropped, unconfirmed, place_failed, ..."),
        BT::OutputPort<bool>("dropped", "it fell out on the way"),
      });
  }

protected:
  bool setGoal(Goal & goal) override;
  BT::NodeStatus onResult(const Result & result) override;
};

// <CallTrigger service="/table_sort/start" message="{answer}"/>: FAILURE when the service says so or does not answer.
class CallTrigger : public BT::StatefulActionNode
{
public:
  CallTrigger(const std::string & name, const BT::NodeConfig & config, rclcpp::Node::SharedPtr node);

  static BT::PortsList providedPorts()
  {
    return {
      BT::InputPort<std::string>("service", "a std_srvs/Trigger service"),
      BT::InputPort<double>("timeout_s", 15.0, "give up after this"),
      BT::OutputPort<std::string>("message", "its answer"),
    };
  }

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

void registerSortNodes(BT::BehaviorTreeFactory & factory, const rclcpp::Node::SharedPtr & node);

}  // namespace so101_bt
