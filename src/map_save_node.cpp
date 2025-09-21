#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Odometry.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/gicp.h>
#include <pcl/common/transforms.h>
#include <pcl_conversions/pcl_conversions.h>
#include <Eigen/Dense>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <pcl/filters/uniform_sampling.h>
#include <csignal>
#include <ctime>
#include <mutex>
#include <pcl/filters/passthrough.h>
#include <pcl/filters/voxel_grid.h>


// 全局点云地图
pcl::PointCloud<pcl::PointXYZ>::Ptr global_cloud(new pcl::PointCloud<pcl::PointXYZ>);
// 局部点云地图
pcl::PointCloud<pcl::PointXYZ>::Ptr local_map_cloud(new pcl::PointCloud<pcl::PointXYZ>);
// 上一帧点云（用于ICP配准）
pcl::PointCloud<pcl::PointXYZ>::Ptr last_cloud(new pcl::PointCloud<pcl::PointXYZ>);
// 当前位姿（从里程计获取）
Eigen::Affine3f current_pose = Eigen::Affine3f::Identity();
// 是否有上一帧数据
bool has_last_cloud = false;
int save_mode = 4;

// 添加互斥锁保护共享资源
std::mutex global_cloud_mutex;
std::mutex local_map_mutex;
std::mutex last_cloud_mutex;

// 信号处理标志
volatile sig_atomic_t save_requested = 0;

// 保存点云地图的函数
void saveMap() {
    try {
        // 检查全局点云是否为空
        if (global_cloud->points.empty()) {
            ROS_WARN("Global cloud is empty! Nothing to save.");
            return;
        }
        
        // 第一步：先进行体素降采样
        pcl::VoxelGrid<pcl::PointXYZ> voxel_grid;
        voxel_grid.setInputCloud(global_cloud);
        voxel_grid.setLeafSize(0.3f, 0.3f, 0.3f);
        pcl::PointCloud<pcl::PointXYZ>::Ptr voxel_filtered(new pcl::PointCloud<pcl::PointXYZ>);
        voxel_grid.filter(*voxel_filtered);
        
        // 第二步：进行均匀采样
        pcl::UniformSampling<pcl::PointXYZ> uniform_sampling;
        uniform_sampling.setInputCloud(voxel_filtered);
        uniform_sampling.setRadiusSearch(0.3f);
        pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
        uniform_sampling.filter(*filtered_cloud);

        // 第三步：保存点云
        // 构建文件名
        time_t rawtime;
        struct tm * timeinfo;
        char buffer[80];
        time (&rawtime);
        timeinfo = localtime(&rawtime);
        strftime(buffer, sizeof(buffer), "%Y%m%d_%H%M%S", timeinfo);
        std::string str_time(buffer);
        std::string filename = "/home/cp/map/dynamiccloud/" + str_time + ".pcd";
        
        // 保存最终处理后的点云
        if (pcl::io::savePCDFileBinary(filename, *filtered_cloud) == 0) {
            ROS_INFO("Successfully saved final global map to %s with %ld points", 
                     filename.c_str(), filtered_cloud->points.size());
        } else {
            ROS_ERROR("Failed to save point cloud to %s", filename.c_str());
        }
    } catch (const std::exception& e) {
        ROS_ERROR("Exception during point cloud saving: %s", e.what());
    } catch (...) {
        ROS_ERROR("Unknown exception during point cloud saving");
    }
}

// 信号处理函数
void signalHandler(int sig) {
    ROS_INFO("Received signal %d. Saving map before shutdown...", sig);
    save_requested = 1;
}

void syncCallback(const sensor_msgs::PointCloud2ConstPtr& cloud_msg, 
                  const nav_msgs::OdometryConstPtr& odom_msg) {
    // 0. 从参数服务器获取当前保存模式（可在运行时动态修改）
    ros::param::get("~save_mode", save_mode);
    
    // 1. 从里程计消息中提取当前位姿
    current_pose.translation() = Eigen::Vector3f(
        odom_msg->pose.pose.position.x,
        odom_msg->pose.pose.position.y,
        odom_msg->pose.pose.position.z
    );
    
    Eigen::Quaternionf quat(
        odom_msg->pose.pose.orientation.w,
        odom_msg->pose.pose.orientation.x,
        odom_msg->pose.pose.orientation.y,
        odom_msg->pose.pose.orientation.z
    );
    current_pose.linear() = quat.toRotationMatrix();

    // 2. 转换ROS点云消息为PCL点云格式
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromROSMsg(*cloud_msg, *cloud);
    
    if (cloud->points.empty()) {
        ROS_WARN("Received empty cloud, skipping");
        return;
    }

    // 3. 点云降采样（提高处理效率）
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
    voxel_filter.setInputCloud(cloud);
    voxel_filter.setLeafSize(0.2f, 0.2f, 0.2f);
    voxel_filter.filter(*filtered_cloud);
    
    // 4. 根据模式选择处理路径
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_to_save(new pcl::PointCloud<pcl::PointXYZ>);
    
    switch(save_mode) {
        case 1: 
            // 模式1: 直接保存原始点云（只做降采样）
            *cloud_to_save = *filtered_cloud;
            ROS_INFO("Mode 1: Saving raw point cloud");
            break;
            
        case 2:
            // 模式2: 使用里程计位姿变换后保存
            pcl::transformPointCloud(*filtered_cloud, *cloud_to_save, current_pose);
            ROS_INFO("Mode 2: Saving odometry-transformed cloud");
            break;
            
        case 3:
            // 模式3: 使用里程计+帧间ICP配准
            {
                std::lock_guard<std::mutex> lock(last_cloud_mutex);
                if (has_last_cloud && !last_cloud->points.empty()) {
                    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
                    icp.setMaxCorrespondenceDistance(1.0);
                    icp.setMaximumIterations(200);
                    icp.setTransformationEpsilon(1e-6);
                    icp.setEuclideanFitnessEpsilon(0.001);
                    
                    icp.setInputSource(filtered_cloud);
                    icp.setInputTarget(last_cloud);
                    icp.align(*cloud_to_save, current_pose.matrix());
                    
                    if (icp.hasConverged()) {
                        ROS_INFO("Mode 3: ICP converged with score: %.6f", icp.getFitnessScore());
                    } else {
                        ROS_WARN("Mode 3: ICP did not converge. Using odometry transformation.");
                        pcl::transformPointCloud(*filtered_cloud, *cloud_to_save, current_pose);
                    }
                } else {
                    pcl::transformPointCloud(*filtered_cloud, *cloud_to_save, current_pose);
                    has_last_cloud = true;
                }
                *last_cloud = *filtered_cloud;
            }
            break;
            
        case 4:
            // 模式4: 里程计+局部地图配准 (使用GICP/NDT，精度更高)
            {
                std::lock_guard<std::mutex> lock(local_map_mutex);
                if (local_map_cloud->points.size() > 0) {
                    // 使用GICP进行配准（比ICP更精确）
                    pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> gicp;
                    gicp.setMaxCorrespondenceDistance(1.0);
                    gicp.setMaximumIterations(100);
                    gicp.setTransformationEpsilon(1e-6);
                    gicp.setInputSource(filtered_cloud);
                    gicp.setInputTarget(local_map_cloud);
                    gicp.align(*cloud_to_save, current_pose.matrix());
                    
                    if (gicp.hasConverged()) {
                        ROS_INFO("Mode 4: GICP converged with score: %.6f", gicp.getFitnessScore());
                        // 更新局部地图：将当前帧添加到局部地图中
                        *local_map_cloud += *cloud_to_save;
                        
                        // 定期对局部地图进行降采样，防止过大
                        static int map_frames = 0;
                        if (++map_frames % 50 == 0) {
                            pcl::PointCloud<pcl::PointXYZ>::Ptr temp_cloud(new pcl::PointCloud<pcl::PointXYZ>);
                            pcl::VoxelGrid<pcl::PointXYZ> map_voxel;
                            map_voxel.setInputCloud(local_map_cloud);
                            map_voxel.setLeafSize(0.05f, 0.05f, 0.05f);
                            map_voxel.filter(*temp_cloud);
                            *local_map_cloud = *temp_cloud;
                        }
                    } else {
                        ROS_WARN("Mode 4: GICP did not converge. Using odometry transformation.");
                        pcl::transformPointCloud(*filtered_cloud, *cloud_to_save, current_pose);
                    }
                } else {
                    // 第一帧，初始化局部地图
                    pcl::transformPointCloud(*filtered_cloud, *cloud_to_save, current_pose);
                    *local_map_cloud = *cloud_to_save;
                }
            }
            break;
            
        default:
            ROS_WARN("Unknown save mode: %d. Using mode 1.", save_mode);
            *cloud_to_save = *filtered_cloud;
            break;
    }
    
    // 5. 更新全局点云地图
    {
        std::lock_guard<std::mutex> lock(global_cloud_mutex);
        *global_cloud += *cloud_to_save;
        ROS_INFO("Global cloud now has %ld points", global_cloud->points.size());
    }
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "map_save_node", ros::init_options::NoSigintHandler);
    ros::NodeHandle nh;
    
    // 设置信号处理
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);
    
    // 创建 message_filters 订阅器
    message_filters::Subscriber<sensor_msgs::PointCloud2> cloud_sub(nh, "/cloud/static", 1);
    message_filters::Subscriber<nav_msgs::Odometry> odom_sub(nh, "/map_odom", 1);
    
    // 定义近似时间同步策略
    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::PointCloud2, nav_msgs::Odometry> SyncPolicy;
    
    // 创建同步器，设置队列大小和时间容差（slop）
    message_filters::Synchronizer<SyncPolicy> sync(SyncPolicy(10), cloud_sub, odom_sub);
    
    // 注册同步回调函数
    sync.registerCallback(boost::bind(&syncCallback, _1, _2));
    
    ROS_INFO("Point cloud mapper started. Using approximate time sync...");
    ROS_INFO("Point cloud mapper started. Accumulating points...");
    
    // 设置循环频率（例如10Hz）
    ros::Rate rate(10);
    
    while (ros::ok()) {
        ros::spinOnce();
        
        // 检查保存请求
        if (save_requested) {
            ROS_INFO("Saving map as requested...");
            saveMap();
            save_requested = 0;
            ros::shutdown();
        }
        
        rate.sleep();
    }
    
    // 节点关闭前保存最终地图
    ROS_INFO("Saving final map...");
    saveMap();
    
    return 0;
}