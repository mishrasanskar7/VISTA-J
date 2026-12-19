# Intelligent Junction Monitoring & Accident Prediction Using Drone View

## Literature Review

- **Name:** Sanskar Mishra
- **University:** Kalinga Institute of Industrial Technology, Bhubaneswar
- **Branch:** Electronics and Computer Science Engineering
- **Date:** 10th June, 2026
- **Made for:** MANIT Bhopal Summer Internship Project (June - 2026) (Domain: Computer Vision)

---

## Research Paper 1

**Title:** Urban Traffic Monitoring and Analysis Using Unmanned Aerial Vehicles (UAVs): A Systematic Literature Review *(Source: Remote Sensing [MDPI])*
**Authors / Year:** Eugen Valentin Butilă and Răzvan Gabriel Boboc, 2022
**Journal:** *Remote Sensing*

### Main Objective
The paper reviews previous research on the use of UAVs/drones for urban traffic monitoring and analysis. It studies how drones are used for vehicle detection, tracking, traffic flow analysis, congestion monitoring, trajectory extraction, and safety-related applications.

### Methodology
- Followed the PRISMA (Preferred Reporting Items for Systematic Reviews and Meta-Analyses) framework for paper selection.
- Used keywords including UAV, drone, traffic monitoring, vehicle detection, congestion, urban, and intersection.
- Initially found 2,557 papers.
- After filtering, selected 34 relevant papers.
- Extracted details including UAV type, camera resolution, flying height, algorithm used, vehicle type, traffic area, and findings.

### Key Findings
- UAVs are increasingly used in traffic monitoring because they provide a wide aerial view of roads and intersections.
- Drone images/videos are useful for vehicle detection, vehicle tracking, trajectory extraction, speed estimation, and congestion monitoring.
- Deep learning methods such as YOLO and other object detection models are becoming more common in UAV traffic analysis.
- UAVs can help in traffic safety analysis and collision-risk prediction.
- Rotary-wing UAVs, especially quadcopters, are commonly used because they can hover and capture stable traffic footage.
- The field is still developing, and more research is needed for real-time processing, legal issues, weather challenges, and large-scale traffic monitoring.

### Limitations
The paper is a review, so it does not propose a new accident prediction model. It mainly summarizes existing work. It also notes that UAV-based traffic monitoring still needs improvement in real-time processing, collision prediction, weather robustness, and practical deployment in urban environments.

---

## Research Paper 2

**Title:** Drone Data Analytics for Measuring Traffic Metrics at Intersections in High-Density Areas *(Source: arXiv preprint)*
**Authors:** Qingwen Pu, Yuan Zhu, Junqing Wang, Hong Yang, Kun Xie, and Shunlai Cui

### Main Objective
The main objective of this paper is to use high-altitude drone videos to collect and analyze traffic data at high-density urban intersections. The paper focuses on vehicle detection, tracking, speed/acceleration calculation, lane-change analysis, traffic density estimation, and traffic conflict identification.

### Methodology Used
The authors used drone videos and computer vision techniques. They improved the YOLOUAV model for detecting vehicles from drone-view images and used tracking methods to follow vehicles across frames and generate vehicle trajectory data. The pipeline includes:
- Drone-based video collection
- Vehicle detection using improved YOLOUAV
- Vehicle tracking
- Speed and acceleration calculation
- UAV offset correction
- Lane-change detection
- Heatmap generation
- Traffic conflict analysis using surrogate safety measures

### Dataset / Input Data
The study collected more than 100 hours of high-altitude drone video from 8 urban intersections in Hohhot, China (**High-Density Intersection Dataset**):
- **Drone height:** ~120 meters
- **Video data:** > 500 GB
- **Images:** > 20 million
- **Road users tracked:** > 1 million
- **Complete lane changes recorded:** > 50,000
- **Vehicle classes:** Cars, buses, and trucks

### Key Findings
- Detects and tracks more than 200 vehicles per frame in dense traffic.
- Generates vehicle trajectories from drone videos.
- Calculates traffic parameters such as speed, acceleration, density, and lane changes.
- Creates heatmaps to show congestion and movement patterns.
- Identifies traffic conflicts using lane-change behavior and surrogate safety measures.
- Demonstrates that drone videos are highly useful for analyzing complex intersections where fixed cameras have limited coverage.

### Limitations / Research Gap
Although the paper performs strong traffic monitoring and conflict analysis, it mainly focuses on traffic metrics and vehicle behavior. It does not create a complete accident prediction system combining multiple factors such as:
- Roadside obstacles
- Tree density
- Sharp curves
- Junction geometry
- Pedestrian risk
- Real-time accident warning

This gap can be a key focus area addressed in the proposed project.

---

## Research Paper 3

**Title:** Real-Time Vehicle Detection and Urban Traffic Behavior Analysis Based on UAV Traffic Videos on Mobile Devices *(Source: arXiv preprint)*
**Authors:** Yuan Zhu, Yanqiang Wang, Yadong An, Hong Yang, and Yiming Pan

### Main Objective
The main objective of this paper is to build a real-time vehicle detection and traffic behavior analysis system using UAV/drone traffic videos on a mobile device. The paper focuses on collecting live drone video, detecting and tracking vehicles, calculating traffic parameters, and visualizing traffic behavior in real time.

### Methodology Used
The authors combined drone technology, deep learning, and mobile app development:
- UAV/drone video for traffic data collection
- YOLOv8 for vehicle detection
- SORT algorithm for multi-object vehicle tracking
- iOS mobile platform
- DJI SDK for drone control and video stream acquisition
- CoreML and Vision framework for model deployment
- Real-time calculation of speed, acceleration, direction, lane-changing behavior, and vehicle count

The system was designed to run directly on mobile devices such as iPad/iPhone rather than relying solely on a server or desktop computer.

### Dataset / Input Data
Real-time UAV traffic video captured using a drone:
- **Drone used:** DJI Mavic Mini
- **Mobile device:** iPad Pro 2020
- **Total real-flight experiment time:** ~62 minutes 39 seconds
- **Conditions:** Normal weather, mild wind, daytime
- Processed live drone video for real-time detection and analysis

### Key Findings
- **Precision:** 98.27%
- **Recall:** 87.93%
- **F1-score:** 92.85% *(a machine learning performance measure indicating overall detection quality)*
- **Speed:** ~30 frames per second
- Detected and tracked vehicles in real time from UAV video.
- Calculated micro traffic parameters (speed, acceleration, direction) and macro traffic parameters (vehicle count, total vehicles, traffic flow direction).
- Provided real-time visualization to understand congestion and traffic movement patterns.

### Limitations / Research Gap
The paper mainly focuses on real-time vehicle detection and traffic behavior analysis. It does not predict accidents or combine multiple risk factors such as:
- Tree density
- Roadside obstacles
- Sharp curves
- Junction risk level
- Pedestrian conflict
- Accident probability prediction

Additionally, performance may be affected by communication delay between the UAV and mobile device, bad weather (rain, snow), and low-light conditions.

---

## Research Paper 4

**Title:** UAV-Based Intelligent Traffic Surveillance System: Real-Time Vehicle Detection, Classification, Tracking, and Behavioral Analysis *(Source: arXiv preprint)*
**Authors:** Ali Khanpour, Tianyi Wang, Afra Vahidi-Shams, Wim Ectors, Farzam Nakhaie, Amirhossein Taheri, and Christian Claudel

### Main Objective
The main objective of this paper is to develop a UAV-based intelligent traffic surveillance system that can detect, classify, track, and analyze vehicle behavior in real urban traffic environments, overcoming the limited coverage and poor flexibility of fixed cameras and road sensors.

### Methodology Used
- UAV-based aerial image/video collection
- Multi-scale template matching for detecting vehicles of different sizes
- Multi-angle template matching for detecting rotated vehicles
- Non-maximum suppression (NMS) to remove duplicate detections
- Kalman filtering for vehicle tracking *(a mathematical algorithm used to estimate the position, speed, and trajectory of a vehicle)*
- Homography-based calibration for speed estimation
- Geofencing, motion filtering, and trajectory deviation analysis for violation detection
- Heatmaps and traffic count visualization for congestion analysis

### Dataset / Input Data
Real UAV aerial footage collected from urban traffic environments:
- **UAV used:** DJI Air 2S
- **Approximate altitude:** 200 meters
- **Locations:** Intersections, roundabouts, and urban road networks
- **Camera quality:** High-resolution aerial video
- **Vehicle categories (5):** Motorcycles, taxis, private cars, pickups, and buses

### Key Findings
- **Detection precision:** 91.8%
- **F1-score:** 90.5%
- **Tracking performance:** MOTA 92.1% (Multiple Object Tracking Accuracy), MOTP 93.7% (Multiple Object Tracking Precision)
- Successfully classified five vehicle types.
- Detected traffic violations including unsafe lane changes, illegal double parking, and crosswalk obstruction.
- Estimated vehicle density across road segments and generated heatmaps for congestion modeling.
- Supported origin-destination tracking and movement direction logging.
- Found that private cars were the most common vehicle type in the studied areas.

### Limitations / Research Gap
The paper focuses mainly on traffic surveillance and violation detection rather than a complete accident prediction system incorporating multiple risk factors such as:
- Tree density
- Roadside obstacles
- Sharp curves
- Junction geometry
- Pedestrian risk
- Weather or visibility conditions

Technical limitations also include:
- Reduced recall in dense traffic/occlusion cases
- Misclassification between similar vehicles (e.g., pickups vs. private cars)
- Tracking drift for very fast vehicles

---

## Research Paper 5

**Title:** A Model for Infrastructure Detection along Highways Based on Remote Sensing Images from UAVs *(Source: Sensors [MDPI])*
**Authors / Year:** Xian Jiang, Qing Cui, Chongguo Wang, Fan Wang, Yingxiang Zhao, Yongjie Hou, Rujun Zhuang, Yunfei Mei, and Gang Shi, 2023
**Journal:** *Sensors*

### Main Objective
The main objective of this paper is to detect and classify highway infrastructure objects using UAV/drone remote sensing images, focusing on roadside infrastructure such as traffic signs, guardrails, culverts, milestones, and monitoring facilities.

### Methodology Used
The authors proposed an improved object detection model called **MSA-CenterNet**, incorporating:
- UAV-based remote sensing images
- CenterNet object detection model with a ResNet50 backbone
- Multi-scale feature fusion
- Attention mechanism
- Small-object detection improvements
- Manual image annotation to build the dataset

The model was designed specifically for UAV images where objects appear very small, tilted, partially occluded, or mixed with complex backgrounds.

### Dataset / Input Data
The authors built a custom highway infrastructure dataset using UAV photography, manually filtering and annotating images covering:
- Culverts
- Alarm posts
- Traffic signs
- Isolated gates
- Milestones
- Kerb signs
- Portal frames
- Monitoring facilities

### Key Findings
- Achieved **86.7% mAP** (mean Average Precision).
- Improved performance by **3.1%** compared to the baseline CenterNet model.
- Outperformed SSD, Faster R-CNN, RetinaNet, and YOLOv5 overall.
- Demonstrated strong performance on small objects such as alarm posts, milestones, and traffic signs.
- Showed that UAV imagery can be used for automatic detection and classification of road infrastructure.

### Limitations / Research Gap
This paper focuses mainly on highway infrastructure detection rather than traffic monitoring or accident prediction. It does not analyze vehicle movement, traffic density, junction behavior, or collision risk, and it is highway-focused rather than junction-focused.

---

## Summary of How These Papers Support the Project

Together, the reviewed papers support this project across seven key areas:
1. Drone-based traffic monitoring
2. Junction/intersection traffic analysis
3. Vehicle detection and tracking
4. Traffic density and congestion analysis
5. Road infrastructure and obstacle detection
6. Risky driving behavior and traffic conflict analysis
7. Foundation for accident prediction using drone imagery

---

## References

1. **Butilă, E. V., & Boboc, R. G. (2022).** *Urban Traffic Monitoring and Analysis Using Unmanned Aerial Vehicles (UAVs): A Systematic Literature Review.* Remote Sensing, 14(3), 620.  
   - **Official Link (DOI):** [https://doi.org/10.3390/rs14030620](https://doi.org/10.3390/rs14030620)  
   - **MDPI:** [https://www.mdpi.com/2072-4292/14/3/620](https://www.mdpi.com/2072-4292/14/3/620)

2. **Pu, Q., Zhu, Y., Wang, J., Yang, H., Xie, K., & Cui, S. (2025).** *Drone Data Analytics for Measuring Traffic Metrics at Intersections in High-Density Areas.* Transportation Research Record, 2679(5).  
   - **Official Link (DOI):** [https://doi.org/10.1177/03611981241311566](https://doi.org/10.1177/03611981241311566)  
   - **arXiv Preprint:** [https://arxiv.org/abs/2411.02349](https://arxiv.org/abs/2411.02349)

3. **Zhu, Y., Wang, Y., An, Y., Yang, H., & Pan, Y. (2024).** *Real-Time Vehicle Detection and Urban Traffic Behavior Analysis Based on UAV Traffic Videos on Mobile Devices.* arXiv preprint arXiv:2402.16246 [cs.CV].  
   - **arXiv:** [https://arxiv.org/abs/2402.16246](https://arxiv.org/abs/2402.16246)  
   - **DOI:** [https://doi.org/10.48550/arXiv.2402.16246](https://doi.org/10.48550/arXiv.2402.16246)

4. **Khanpour, A., Wang, T., Vahidi-Shams, A., Ectors, W., Nakhaie, F., Taheri, A., & Claudel, C. (2025).** *UAV-Based Intelligent Traffic Surveillance System: Real-Time Vehicle Detection, Classification, Tracking, and Behavioral Analysis.* arXiv preprint arXiv:2509.04624 [cs.CV].  
   - **arXiv:** [https://arxiv.org/abs/2509.04624](https://arxiv.org/abs/2509.04624)  
   - **DOI:** [https://doi.org/10.48550/arXiv.2509.04624](https://doi.org/10.48550/arXiv.2509.04624)

5. **Jiang, X., Cui, Q., Wang, C., Wang, F., Zhao, Y., Hou, Y., Zhuang, R., Mei, Y., & Shi, G. (2023).** *A Model for Infrastructure Detection along Highways Based on Remote Sensing Images from UAVs.* Sensors, 23(8), 3847.  
   - **Official Link (DOI):** [https://doi.org/10.3390/s23083847](https://doi.org/10.3390/s23083847)  
   - **MDPI:** [https://www.mdpi.com/1424-8220/23/8/3847](https://www.mdpi.com/1424-8220/23/8/3847)

