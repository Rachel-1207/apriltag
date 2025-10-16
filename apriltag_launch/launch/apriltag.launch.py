# launch/bringup.launch.py
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution, TextSubstitution

def generate_launch_description():
    # 可覆寫的顏色相機配置（預設 1280x720@30）
    color_profile = LaunchConfiguration(
        'color_profile',
        default=TextSubstitution(text='640x360x30')
    )

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('realsense2_camera'),
                'launch',
                'rs_launch.py'
            ])
        ),
        launch_arguments={
            'rgb_module.color_profile': color_profile,
            'depth_module.enable': 'false',
            # 如果你要對齊深度到彩色，可順便打開（選用）
            # 'align_depth.enable': 'true',
            # 若要固定相機命名空間也可加（預設 camera）
            # 'camera_name': 'camera'
        }.items()
    )

    detector_node = Node(
        package='tag_detector',
        executable='test111',
        name='detector_node',
        output='screen',
        # 若你的節點訂閱特定 topic，可在這裡做 remap（範例）
        remappings=[
            ('/image', '/camera/camera/color/image_raw'),
            ('/camera_info', '/camera/camera/color/camera_info'),
        ]
    )

    return LaunchDescription([
        realsense_launch,
        detector_node
    ])
