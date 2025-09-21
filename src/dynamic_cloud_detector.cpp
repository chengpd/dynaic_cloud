// Copyright 2023 amsl

#include <algorithm>
#include <string>
#include <vector>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>   // 用于体素网格滤波
#include <pcl/filters/passthrough.h>  // 用于直通滤波
#include <pcl/filters/conditional_removal.h> // 需要包含此头文件
#include <pcl/common/transforms.h>     // 用于坐标变换
#include <Eigen/Dense>                // 用于构建变换矩阵
#include <Eigen/Geometry>
#include "dynamic_cloud_detector/dynamic_cloud_detector.h"
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/TransformStamped.h>

DynamicCloudDetector::DynamicCloudDetector(void)
  : local_nh_("~")
  , listener_(tf_buffer_)
  , obstacles_cloud_sub_(nh_, "/velodyne_obstacles", 10)
  , odom_sub_(nh_, "/odom/complement", 10)
  , sync_(sync_subs(10), obstacles_cloud_sub_, odom_sub_)
  , tf_broadcaster_()
{
  local_nh_.param("resolution", resolution_, {0.2});
  local_nh_.param("width", width_, {40.0});
  local_nh_.param("occupancy_threshold", occupancy_threshold_, {0.2});
  local_nh_.param("beam_num", beam_num_, {720});
  local_nh_.param("log_odds_increase", log_odds_increase_, {0.4});
  local_nh_.param("log_odds_decrease", log_odds_decrease_, {0.2});

  grid_width_ = width_ / resolution_;
  grid_num_ = grid_width_ * grid_width_;
  width_2_ = width_ / 2.0;
  grid_width_2_ = grid_width_ / 2.0;

  dynamic_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/cloud/dynamic", 1);
  static_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/cloud/static", 1);
  grid_pub_ = local_nh_.advertise<nav_msgs::OccupancyGrid>("/occupancy_grid", 1);
  map_odom_pub_ = local_nh_.advertise<nav_msgs::Odometry>("/map_odom", 1);

  sync_.registerCallback(boost::bind(&DynamicCloudDetector::callback, this, _1, _2));

  occupancy_grid_map_.resize(grid_num_);

  std::cout << "=== dynamic cloud detector ===" << std::endl;
  std::cout << "resolution: " << resolution_ << std::endl;
  std::cout << "width: " << width_ << std::endl;
  std::cout << "width_2: " << width_2_ << std::endl;
  std::cout << "grid_num: " << grid_num_ << std::endl;
  std::cout << "occupancy_threshold: " << occupancy_threshold_ << std::endl;
  std::cout << "log_odds_increase: " << log_odds_increase_ << std::endl;
  std::cout << "log_odds_decrease: " << log_odds_decrease_ << std::endl;
}

void DynamicCloudDetector::callback(
    const sensor_msgs::PointCloud2ConstPtr& msg_obstacles_cloud,
    const nav_msgs::OdometryConstPtr& msg_odom)
{
  // const double start_time = ros::Time::now().toSec();
  static Eigen::Vector2d last_odom_position(
      msg_odom->pose.pose.position.x,
      msg_odom->pose.pose.position.y);
  static double last_yaw = tf2::getYaw(msg_odom->pose.pose.orientation);

  nav_msgs::Odometry map_odom = *msg_odom;

  // 发布 odom 到 base_link 的动态 TF 变换
  geometry_msgs::TransformStamped odom_trans;

  // 设置时间戳和坐标系
  odom_trans.header.stamp = msg_odom->header.stamp; // 使用里程计消息的时间戳
  odom_trans.header.frame_id = "body";              // 父坐标系通常是 "odom"
  odom_trans.child_frame_id = "local_map";         // 子坐标系通常是 "base_link"，请根据你的实际坐标系树修改

  // 从里程计消息中提取位置和姿态来设置变换
  odom_trans.transform.translation.x = 0;
  odom_trans.transform.translation.y = 0;
  odom_trans.transform.translation.z = 0;
   // 使用Eigen进行四元数求逆
  Eigen::Quaternionf quat(
    msg_odom->pose.pose.orientation.w,
    msg_odom->pose.pose.orientation.x,
    msg_odom->pose.pose.orientation.y,
    msg_odom->pose.pose.orientation.z
  );
  
  // 对四元数取逆
  quat = quat.inverse();
  
  // 将结果赋值回变换消息
  odom_trans.transform.rotation.w = quat.w();
  odom_trans.transform.rotation.x = quat.x();
  odom_trans.transform.rotation.y = quat.y();
  odom_trans.transform.rotation.z = quat.z();


  std::cout << "------------------------------------ callback ------------------------------------" << std::endl;
  CloudXYZINPtr cloud_ptr(new CloudXYZIN);
  pcl::fromROSMsg(*msg_obstacles_cloud, *cloud_ptr);
  std::cout << "received cloud size: " << cloud_ptr->points.size() << std::endl;


  // 1. 降采样：使用体素网格滤波减少数据量，提高处理效率
  pcl::VoxelGrid<PointXYZIN> voxel_filter;
  CloudXYZINPtr cloud_downsampled(new CloudXYZIN);
  voxel_filter.setInputCloud(cloud_ptr);
  voxel_filter.setLeafSize(0.2f, 0.2f, 0.2f); // 设置体素大小
  voxel_filter.filter(*cloud_downsampled);
  std::cout << "After downsampling: " << cloud_downsampled->points.size() << " points" << std::endl;

  // 2. 坐标变换：将点云变换到目标坐标系（例如，从传感器坐标系变换到机器人基坐标系）
  // 假设需要先进行一个变换：绕Y轴旋转-15度，并平移(0.0, 0.0, 0.0)
  Eigen::Affine3f transform = Eigen::Affine3f::Identity();
  transform.translation() << 0.0, 0.0, 0.0;    // 设置平移向量 (x, y, z)
  transform.rotate(Eigen::AngleAxisf(0.0, Eigen::Vector3f::UnitY())); // 绕Y轴旋转-0.26弧度
  // 应用变换
  CloudXYZINPtr cloud_transformed(new CloudXYZIN);
  pcl::transformPointCloud(*cloud_downsampled, *cloud_transformed, transform);
  // std::cout << "After transformation: " << cloud_transformed->points.size() << " points" << std::endl;

  // 3. 直通滤波：使用条件滤波器，同时过滤XYZ三个方向的范围
  pcl::ConditionOr<PointXYZIN>::Ptr range_cond (new pcl::ConditionOr<PointXYZIN> ()); // 注意这里改用 ConditionOr

  // 定义立方体的边界 [x_min, x_max, y_min, y_max, z_min, z_max]
  const float x_min = -7.0, x_max = 0.0;
  const float y_min = -1.0, y_max = 1.0;
  const float z_min = -0.3,  z_max = 1.5;

  // 添加条件：点只要满足以下任意一个“超出范围”的条件，就会被保留
  // 1. X坐标小于下界
  range_cond->addComparison (pcl::FieldComparison<PointXYZIN>::ConstPtr (new pcl::FieldComparison<PointXYZIN> ("x", pcl::ComparisonOps::LT, x_min)));
  // 2. X坐标大于上界
  range_cond->addComparison (pcl::FieldComparison<PointXYZIN>::ConstPtr (new pcl::FieldComparison<PointXYZIN> ("x", pcl::ComparisonOps::GT, x_max)));
  // 3. Y坐标小于下界
  range_cond->addComparison (pcl::FieldComparison<PointXYZIN>::ConstPtr (new pcl::FieldComparison<PointXYZIN> ("y", pcl::ComparisonOps::LT, y_min)));
  // 4. Y坐标大于上界
  range_cond->addComparison (pcl::FieldComparison<PointXYZIN>::ConstPtr (new pcl::FieldComparison<PointXYZIN> ("y", pcl::ComparisonOps::GT, y_max)));
  // 5. Z坐标小于下界
  range_cond->addComparison (pcl::FieldComparison<PointXYZIN>::ConstPtr (new pcl::FieldComparison<PointXYZIN> ("z", pcl::ComparisonOps::LT, z_min)));
  // 6. Z坐标大于上界
  range_cond->addComparison (pcl::FieldComparison<PointXYZIN>::ConstPtr (new pcl::FieldComparison<PointXYZIN> ("z", pcl::ComparisonOps::GT, z_max)));

  // 创建并设置滤波器
  pcl::ConditionalRemoval<PointXYZIN> condrem;
  condrem.setCondition (range_cond);
  condrem.setInputCloud (cloud_transformed);
  condrem.setKeepOrganized (false); // 如果不需要保持点云结构，false会更高效

  // 应用滤波器，输出的是立方体区域外的点
  CloudXYZINPtr cloud_filtered (new CloudXYZIN);
  condrem.filter (*cloud_filtered);
  cloud_ptr = cloud_filtered;
  std::cout << "After multi-pass filtering: " << cloud_ptr->points.size() << " points" << std::endl;

  // transform pointcloud to base frame

  const std::string sensor_frame_id = remove_first_slash(msg_obstacles_cloud->header.frame_id);
  const std::string base_frame_id = remove_first_slash(msg_odom->child_frame_id);
  try
  {
    geometry_msgs::TransformStamped transform;
    transform = tf_buffer_.lookupTransform(base_frame_id, sensor_frame_id, ros::Time(0));
    const Eigen::Matrix4d mat = tf2::transformToEigen(transform.transform).matrix().cast<double>();
    pcl::transformPointCloud(*cloud_ptr, *cloud_ptr, mat);
    cloud_ptr->header.frame_id = base_frame_id;
  }
  catch (tf2::TransformException& ex)
  {
    std::cout << ex.what() << std::endl;
    return;
  }

  // transform occupancy grid map
  const Eigen::Vector2d odom_position(msg_odom->pose.pose.position.x, msg_odom->pose.pose.position.y);
  const double yaw = tf2::getYaw(msg_odom->pose.pose.orientation);
  const Eigen::Vector2d diff_odom =
      Eigen::Rotation2Dd(-last_yaw).toRotationMatrix() * (odom_position - last_odom_position);
  double diff_yaw = yaw - last_yaw;
  diff_yaw = atan2(sin(diff_yaw), cos(diff_yaw));
  std::cout << "diff odom: " << diff_odom.transpose() << std::endl;
  std::cout << "diff yaw: " << diff_yaw << std::endl;

  transform_occupancy_grid_map(-diff_odom, -diff_yaw, occupancy_grid_map_);

  input_cloud_to_occupancy_grid_map(cloud_ptr);

  publish_occupancy_grid_map(msg_odom->header.stamp, "local_map");

  CloudXYZINPtr dynamic_cloud_ptr(new CloudXYZIN);
  dynamic_cloud_ptr->header = cloud_ptr->header;
  CloudXYZINPtr static_cloud_ptr(new CloudXYZIN);
  static_cloud_ptr->header = cloud_ptr->header;
  devide_cloud(cloud_ptr, dynamic_cloud_ptr, static_cloud_ptr);

  dynamic_pub_.publish(dynamic_cloud_ptr);
  static_pub_.publish(static_cloud_ptr);
  map_odom_pub_.publish(map_odom);
  // 发送变换
  tf_broadcaster_.sendTransform(odom_trans);

  last_odom_position = odom_position;
  last_yaw = yaw;
  // std::cout << "time: " << ros::Time::now().toSec() - start_time << "[s]" << std::endl;
}

void DynamicCloudDetector::input_cloud_to_occupancy_grid_map(const CloudXYZINPtr& cloud_ptr)
{
  std::cout << "--- input cloud to occupancy grid map ---" << std::endl;
  std::vector<double> beam_list(beam_num_, sqrt(2) * width_2_);
  const double beam_angle_resolution = 2.0 * M_PI / static_cast<double>(beam_num_);

  // occupancy_grid_map_.clear();
  // occupancy_grid_map_.resize(grid_num_);
  const int cloud_size = cloud_ptr->points.size();
  std::vector<bool> obstacle_indices(grid_num_, false);
  for (int i = 0; i < cloud_size; i++)
  {
    const auto& p = cloud_ptr->points[i];
    if (!is_valid_point(p.x, p.y))
    {
      continue;
    }
    // occupancy_grid_map_[get_index_from_xy(p.x, p.y)].add_log_odds(0.01);
    const double distance = sqrt(p.x * p.x + p.y * p.y);
    const double direction = atan2(p.y, p.x);
    const int beam_index = (direction + M_PI) / beam_angle_resolution;
    if (0 <= beam_index && beam_index < beam_num_)
    {
      beam_list[beam_index] = std::min(beam_list[beam_index], distance);
    }
    const int index = get_index_from_xy(p.x, p.y);
    if (index < 0 || grid_num_ <= index)
    {
      continue;
    }
    obstacle_indices[get_index_from_xy(p.x, p.y)] = true;
  }

  for (int i = 0; i < grid_num_; i++)
  {
    if (obstacle_indices[i])
    {
      occupancy_grid_map_[i].add_log_odds(log_odds_increase_);
    }
  }

  set_clear_grid_cells(beam_list, obstacle_indices, occupancy_grid_map_);
}

void DynamicCloudDetector::devide_cloud(
    const CloudXYZINPtr& cloud,
    CloudXYZINPtr& dynamic_cloud,
    CloudXYZINPtr& static_cloud)
{
  dynamic_cloud->points.clear();
  static_cloud->points.clear();
  for (const auto& pt : cloud->points)
  {
    if (-width_2_ <= pt.x && pt.x <= width_2_ && -width_2_ <= pt.y && pt.y <= width_2_)
    {
      const int index = get_index_from_xy(pt.x, pt.y);
      if (0 <= index && index < grid_num_)
      {
        const double occupancy = occupancy_grid_map_[index].get_occupancy();
        if (occupancy < occupancy_threshold_)
        {
          dynamic_cloud->points.push_back(pt);
        }
        else
        {
          static_cloud->points.push_back(pt);
        }
      }
    }
  }
}

double DynamicCloudDetector::get_x_from_index(const int index)
{
  return (get_x_index_from_index(index) - grid_width_2_) * resolution_;
}

double DynamicCloudDetector::get_y_from_index(const int index)
{
  return (get_y_index_from_index(index) - grid_width_2_) * resolution_;
}

void DynamicCloudDetector::publish_occupancy_grid_map(const ros::Time& stamp, const std::string& frame_id)
{
  std::cout << "--- publish occupancy grid map ---" << std::endl;
  nav_msgs::OccupancyGrid og;
  og.header.stamp = stamp;
  og.header.frame_id = frame_id;
  og.info.resolution = resolution_;
  og.info.width = grid_width_;
  og.info.height = grid_width_;
  og.info.origin.position.x = -width_2_;
  og.info.origin.position.y = -width_2_;
  og.info.origin.orientation.w = 1.0;
  og.data.resize(grid_num_);
  for (int i = 0; i < grid_num_; i++)
  {
    og.data[i] = occupancy_grid_map_[i].get_occupancy() * 100;
  }
  grid_pub_.publish(og);
}

std::string DynamicCloudDetector::remove_first_slash(std::string frame_id)
{
  const int slash_pos = frame_id.find('/');
  if (slash_pos == 0)
  {
    frame_id.erase(0, 1);
  }
  return frame_id;
}

void DynamicCloudDetector::transform_occupancy_grid_map(
    const Eigen::Vector2d& translation,
    double diff_yaw,
    OccupancyGridMap& map)
{
  const double dx = translation(0);
  const double dy = translation(1);
  const double c_yaw = cos(diff_yaw);
  const double s_yaw = sin(diff_yaw);

  std::cout
      << "scrolling\n\tdx: "
      << dx
      << ", dy: "
      << dy
      << ", cos(theta): "
      << c_yaw
      << ", sin(theta)"
      << s_yaw
      << std::endl;

  const double dx_grid = dx / resolution_;
  const double dy_grid = dy / resolution_;
  std::cout << "dx_grid: " << dx_grid << std::endl;
  std::cout << "dy_grid: " << dy_grid << std::endl;

  Eigen::Matrix3d affine;
  affine << c_yaw, -s_yaw, dx_grid,
      s_yaw, c_yaw, dy_grid,
      0, 0, 1;
  std::cout << "forward affine:\n"
            << affine << std::endl;
  const Eigen::Matrix3d affine_inverse = affine.inverse();
  std::cout << "reversed affine:\n"
            << affine_inverse << std::endl;

  OccupancyGridMap ogm(grid_num_);
  // const int show_i = grid_num_ * 0.5 + grid_width_ - 1;
  for (int i = 0; i < grid_num_; i++)
  {
    // if(i == show_i)
    //     std::cout << "i: " << i << std::endl;
    const double x_i = get_x_index_from_index(i) - grid_width_2_;
    const double y_i = get_y_index_from_index(i) - grid_width_2_;
    Eigen::Vector3d ogm_i(x_i, y_i, 1);
    // if(i == show_i)
    //     std::cout << "ogm_i.transpose(): " << ogm_i.transpose() << std::endl;
    // if(i == show_i)
    //     std::cout << x_i * resolution_ << ", " << y_i * resolution_ << std::endl;
    Eigen::Vector3d map_i = affine_inverse * ogm_i;
    // if(i == show_i)
    //     std::cout << "map_i.transpose(): " << map_i.transpose() << std::endl;
    // if(i == show_i)
    //     std::cout << map_i(0) * resolution_ << ", " << map_i(1) * resolution_ << std::endl;

    // bilinear interpolation
    const int x_0 = std::floor(map_i(0));
    const int x_1 = x_0 + 1;
    const int y_0 = std::floor(map_i(1));
    const int y_1 = y_0 + 1;
    // if(i == show_i)
    //     std::cout << x_0 << ", " << x_1 << ", " << y_0 << ", " << y_1 << std::endl;
    if (x_0 < -grid_width_2_ || grid_width_2_ <= x_1)
    {
      continue;
    }
    if (y_0 < -grid_width_2_ || grid_width_2_ <= y_1)
    {
      continue;
    }
    const int index_0_0 = (y_0 + grid_width_2_) * grid_width_ + x_0 + grid_width_2_;
    const int index_0_1 = (y_1 + grid_width_2_) * grid_width_ + x_0 + grid_width_2_;
    const int index_1_0 = (y_0 + grid_width_2_) * grid_width_ + x_1 + grid_width_2_;
    const int index_1_1 = (y_1 + grid_width_2_) * grid_width_ + x_1 + grid_width_2_;
    // if(i == show_i)
    //     std::cout << index_0_0 << ", " << index_0_1 << ", " << index_1_0 << ", " << index_1_1 << std::endl;

    const Eigen::Vector2d y_vec(y_1 - map_i(1), map_i(1) - y_0);
    const Eigen::Vector2d x_vec(x_1 - map_i(0), map_i(0) - x_0);
    Eigen::Matrix2d value_mat;
    // value_mat << map[index_0_0].get_log_odds(), map[index_1_0].get_log_odds(),
    //              map[index_0_1].get_log_odds(), map[index_1_1].get_log_odds();
    value_mat << map[index_0_0].get_occupancy(), map[index_1_0].get_occupancy(),
        map[index_0_1].get_occupancy(), map[index_1_1].get_occupancy();

    const double ogm_value = y_vec.transpose() * value_mat * x_vec;
    ogm[i].log_odds = std::log(ogm_value / (1 - ogm_value));
    // if(i == show_i)
    //     std::cout << "\033[31m" << ogm_value << "\033[0m" << std::endl;
  }
  map.clear();
  map = ogm;
}

void DynamicCloudDetector::set_clear_grid_cells(
    const std::vector<double>& beam_list,
    const std::vector<bool>& obstacle_indices,
    OccupancyGridMap& map)
{
  std::vector<bool> clear_indices(grid_num_, false);
  const double beam_angle_resolution = 2.0 * M_PI / static_cast<double>(beam_num_);
  for (int i = 0; i < beam_num_; i++)
  {
    double direction = i * beam_angle_resolution - M_PI;
    direction = atan2(sin(direction), cos(direction));
    // std::cout << i << ": " << direction << ", " << beam_list[i] << std::endl;
    const double c = cos(direction);
    const double s = sin(direction);
    for (double range = 0.0; range < beam_list[i]; range += resolution_)
    {
      const double x = range * c;
      const double y = range * s;
      if (is_valid_point(x, y))
      {
        const int index = get_index_from_xy(x, y);
        if (!obstacle_indices[index])
        {
          clear_indices[index] = true;
        }
        else
        {
          break;
        }
      }
      else
      {
        break;
      }
    }
  }
  for (int i = 0; i < grid_num_; ++i)
  {
    if (clear_indices[i])
    {
      map[i].add_log_odds(-log_odds_decrease_);
    }
  }
}

void DynamicCloudDetector::process(void)
{
  ros::spin();
}
