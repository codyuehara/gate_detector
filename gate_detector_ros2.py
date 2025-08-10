# gate_detector_ros2.py
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import torch

from Alphapilot_Gate_Detector import UNet5, infer_image  # import from core module

class GateDetectorNode(Node):
    def __init__(self):
        super().__init__('gate_detector_node')

        # Declare parameters
        self.declare_parameter('model_path', 'model_ep020.pth')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('corner_thresh', 0.2)

        model_path = self.get_parameter('model_path').value
        device = self.get_parameter('device').value
        self.corner_thresh = self.get_parameter('corner_thresh').value

        # Load model
        self.device = device
        self.model = UNet5()
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device).eval()

        self.bridge = CvBridge()

        # Subscriber
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.get_logger().info(f"Gate detector node started. Using model: {model_path}")

    def image_callback(self, msg: Image):
        cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gates, _, _ = infer_image(
            self.model,
            cv_img,
            device=self.device,
            corner_thresh=self.corner_thresh
        )
        self.get_logger().info(f"Detected {len(gates)} gates: {gates}")


def main(args=None):
    rclpy.init(args=args)
    node = GateDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
