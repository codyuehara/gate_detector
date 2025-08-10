# gate_detector
ROS2 Node that takes input of camera images, uses a U-Net CNN to detect corners of a gate as well as corresponding PAFs then scores most likely associated corners and outputs Gate message to ros2 topic. 

## Dependencies
- numpy → arrays & math
- opencv-python → image processing & NMS visualization
- Pillow → optional image I/O
- scipy → Hungarian assignment for corner pairing (linear_sum_assignment)
- torch & torchvision → U-Net model and training tools