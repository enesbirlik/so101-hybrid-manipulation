// Every tree in trees/ must load with the registered nodes (names and ports checked by the
// factory), and Overview must choose cubes the way the trees expect. No action servers needed.
#include "so101_bt/ros_nodes.hpp"

#include <gtest/gtest.h>

#include <filesystem>

namespace fs = std::filesystem;

class Trees : public ::testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}
};

TEST_F(Trees, AllTreesLoad)
{
  auto node = rclcpp::Node::make_shared("so101_bt_test");
  int n = 0;
  for (const auto & entry : fs::directory_iterator(TREES_DIR)) {
    if (entry.path().extension() != ".xml") {
      continue;
    }
    BT::BehaviorTreeFactory factory;
    so101_bt::registerNodes(factory, node);
    EXPECT_NO_THROW(factory.createTreeFromFile(entry.path().string())) << entry.path();
    ++n;
  }
  EXPECT_GT(n, 0);
}

// The classical tree with stand-in leaves: the first PlaceCube fails, as a drop or otherwise.
static void run_classic(bool dropped, int & picks, int & places)
{
  BT::BehaviorTreeFactory factory;
  picks = places = 0;
  factory.registerSimpleAction("Overview", [](BT::TreeNode & n) {
      n.setOutput("cube_id", std::string("cube_1"));
      return BT::NodeStatus::SUCCESS;
    }, {BT::InputPort<std::string>("prefer"), BT::OutputPort<std::string>("cube_id"), BT::OutputPort<int>("cube_count")});
  factory.registerSimpleAction("PickCube", [&](BT::TreeNode &) {++picks; return BT::NodeStatus::SUCCESS;},
    {BT::InputPort<std::string>("cube_id"), BT::OutputPort<std::string>("failed_phase")});
  factory.registerSimpleAction("PlaceCube", [&](BT::TreeNode & n) {
      const bool ok = ++places > 1;
      n.setOutput("dropped", !ok && dropped);
      return ok ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }, {BT::InputPort<double>("x_cm"), BT::InputPort<double>("y_cm"), BT::OutputPort<bool>("dropped")});
  auto blackboard = BT::Blackboard::create();
  blackboard->set("cube", std::string(""));
  blackboard->set("place_x_cm", 20.0);
  blackboard->set("place_y_cm", 0.0);
  auto tree = factory.createTreeFromFile(std::string(TREES_DIR) + "/pick_place_classic.xml", blackboard);
  EXPECT_EQ(tree.tickWhileRunning(), BT::NodeStatus::SUCCESS);
}

TEST(ClassicTree, PicksADroppedCubeAgain)
{
  int picks, places;
  run_classic(true, picks, places);
  EXPECT_EQ(picks, 2);
  EXPECT_EQ(places, 2);
}

TEST(ClassicTree, KeepsTheHeldCubeAfterAnotherFailure)
{
  int picks, places;
  run_classic(false, picks, places);
  EXPECT_EQ(picks, 1);
  EXPECT_EQ(places, 2);
}

TEST(Overview, PrefersRequestedCube)
{
  const auto c = so101_bt::Overview::choose(
    R"({"cubes":[{"id":"cube_1","stable":true},{"id":"cube_3","stable":false}]})", "3");
  EXPECT_TRUE(c.ok);
  EXPECT_EQ(c.cube_id, "cube_3");
  EXPECT_EQ(c.count, 2);
}

TEST(Overview, FirstStableOtherwise)
{
  const auto c = so101_bt::Overview::choose(
    R"({"cubes":[{"id":"cube_1","stable":false},{"id":"cube_2","stable":true}]})", "");
  EXPECT_EQ(c.cube_id, "cube_2");
}

TEST(Overview, UnstableWhenNothingElse)
{
  const auto c = so101_bt::Overview::choose(R"({"cubes":[{"id":"cube_4","stable":false}]})", "9");
  EXPECT_TRUE(c.ok);
  EXPECT_EQ(c.cube_id, "cube_4");
}

TEST(Overview, NoCubeFails)
{
  const auto c = so101_bt::Overview::choose(R"({"cubes":[],"error":"busy"})", "");
  EXPECT_FALSE(c.ok);
  EXPECT_EQ(c.error, "busy");
}

TEST(Overview, BadJsonFails)
{
  EXPECT_FALSE(so101_bt::Overview::choose("not json", "").ok);
}
