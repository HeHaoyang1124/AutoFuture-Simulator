#!/usr/bin/env python3
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    sim_share = get_package_share_directory('autofuture_sim')
    sim_config = os.path.join(sim_share, 'config', 'simulation.yaml')
    map_csv = os.path.join(sim_share, 'maps', 'small_track.csv')

    with open(sim_config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    sim_params = {}
    for key, value in config.get('camera_node', {}).get('ros__parameters', {}).items():
        sim_params['camera_' + key] = value
    for key, value in config.get('lidar', {}).get('ros__parameters', {}).items():
        sim_params['lidar_' + key] = value

    ros_domain_id = LaunchConfiguration('ros_domain_id')
    visualize = LaunchConfiguration('visualize')
    use_foxglove = LaunchConfiguration('use_foxglove')

    vehicle_dynamics_node = Node(
        package='autofuture_sim',
        executable='vehicle_dynamics_node',
        name='vehicle_dynamics_node',
        output='screen',
        parameters=[sim_config],
    )

    map_node = Node(
        package='autofuture_sim',
        executable='map_node',
        name='map_node',
        output='screen',
        parameters=[sim_config, {
            'map_csv': map_csv,
        }],
    )

    simulator_node = Node(
        package='autofuture_sim',
        executable='simulator_node',
        name='simulator_node',
        output='screen',
        parameters=[sim_params, {
            'visualize': ParameterValue(visualize, value_type=bool),
            'enable_camera': True,
            'enable_lidar': True,
        }],
    )

    foxglove_bridge = Node(
        package='foxglove_bridge',
        executable='foxglove_bridge',
        name='foxglove_bridge',
        output='screen',
        parameters=[{
            'port': 8765,
        }],
        condition=IfCondition(use_foxglove),
    )

    return LaunchDescription([
        DeclareLaunchArgument('ros_domain_id', default_value='0'),
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '0'),
        SetEnvironmentVariable('ROS_DOMAIN_ID', ros_domain_id),
        DeclareLaunchArgument('visualize', default_value='true'),
        DeclareLaunchArgument('use_foxglove', default_value='true'),
        vehicle_dynamics_node,
        map_node,
        simulator_node,
        foxglove_bridge,
    ])