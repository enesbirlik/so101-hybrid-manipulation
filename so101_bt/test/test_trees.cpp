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
