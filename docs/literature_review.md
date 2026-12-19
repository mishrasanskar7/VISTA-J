### INTELLIGENT JUNCTION MONTIORING & ACCIDENT PREDICTION 

### USING DRONE VIEW 

### LITERATURE REVIEW 

#### Name: Sanskar Mishra 

#### Branch: Electronics and Computer Science Engineering 

#### Date: 10<sup>th</sup> June, 2026 

**Made: For MANIT Bhopal Summer Research Intern Project (Domain: Computer Vision)** 

### RESEARCH PAPER - 1 

**Title:** 

**Urban Traf** **c Monitoring and Analysis Using Unmanned Aerial Vehicles (UAVs): A Systematic Literature Review (Source: Remote Sensing \[MDPI\])** 

**Authors / Year:** 

**Eugen Valentin Butilă and Răzvan Gabriel Boboc, 2022** 

**Journal:** 

**Remote Sensing** 

**Main Objective:** 

**The paper reviews previous research on the use of UAVs/drones for urban traf** **c monitoring and analysis. It studies how drones are used for vehicle detection, tracking, traf** **c ow analysis, congestion monitoring, trajectory extraction, and safety-related applications.** 

**Methodology:** 

 **Followed PRISMA (Preferred Reporting Items for Systematic reviews and Meta-Analyses) framework for paper selection.** 

 **Used keywords like UAV, drone, traf** **c monitoring, vehicle detection, congestion, urban, intersection.** 

 **Initially found 2557 papers.** 

 **After ltering, selected 34 relevant papers.** 

 **Extracted details like UAV type, camera resolution, ying height, algorithm used, vehicle type, traf** **c area, and ndings.** 

**Key Findings:** 

 **UAVs are increasingly being used in traf** **c monitoring because they provide a wide aerial view of roads and intersections.** 

 **Drone images/videos are useful for vehicle detection, vehicle tracking, trajectory extraction, speed estimation, and congestion monitoring.** 

 **Deep learning methods such as YOLO and other object detection models are becoming more common in UAV traf** **c analysis.** 

 **UAVs can help in traf** **c safety analysis and collision-risk prediction.** 

 **Rotary-wing UAVs, especially quadcopters, are commonly used because they can hover and capture stable traf** **c footage.** 

 **The eld is still developing, and more research is needed for real-time processing, legal issues, weather challenges, and large-scale traf** **c monitoring.** 

**Limitations:** 

**The paper is a review, so it does not propose a new accident prediction model. It mainly summarizes existing work. Also, it mentions that UAV-based traf** **c monitoring still needs improvement in areas like real-time processing, collision prediction, weather robustness, and practical deployment in urban environments.** 

### RESEARCH PAPER – 2 

**Title:** 

**Drone Data Analytics for Measuring Traf** **c Metrics at Intersections in High-Density Areas (Source: arXvi preprint)** 

**Authors:** 

**Qingwen Pu, Yuan Zhu, Junqing Wang, Hong Yang, Kun Xie, and Shunlai Cui** 

**Main Objective:** 

**The main objective of this paper is to use high-altitude drone videos to collect and analyze traf** **c data at high-density urban intersections. The paper focuses on vehicle detection, tracking, speed/acceleration calculation, lane-change analysis, traf** **c density estimation, and traf** **c con** **ict identi** **cation.** 

**Methodology Used:** 

**The authors used drone videos and computer vision techniques. They improved the YOLOUAV model for detecting vehicles from drone-view images. They also used tracking methods to follow vehicles across frames and generate vehicle trajectory data.** 

**The paper includes:** 

 **Drone-based video collection** 

 **Vehicle detection using improved YOLOUAV** 

 **Vehicle tracking** 

 **Speed and acceleration calculation** 

 **UAV offset correction** 

 **Lane-change detection** 

 **Heatmap generation** 

 **Traf** **c con** **ict analysis using surrogate safety measures** 

**Dataset / Input Data:** 

**The study collected more than 100 hours of high-altitude drone video from 8 urban intersections in Hohhot, China.** 

**Important dataset details:** 

 **Drone height: around 120 meters** 

 **More than 500 GB video data** 

 **More than 20 million images** 

 **More than 1 million road users tracked** 

 **More than 50,000 complete lane changes recorded** 

 **Vehicles included cars, buses, and trucks** 

**The dataset is called the High-Density Intersection Dataset.** 

**Key Findings:** 

 **The system can detect and track more than 200 vehicles per frame in dense traf** **c.** 

 **It can generate vehicle trajectories from drone videos.** 

 **It can calculate traf** **c parameters such as speed, acceleration, density, and lane changes.** 

 **It can create heatmaps to show congestion and movement patterns.** 

 **It can identify traf** **c con** **icts using lane-change behavior and surrogate safety measures.** 

 **The paper shows that drone videos are highly useful for analyzing complex intersections where xed cameras may have limited coverage.** 

| **Limitations / Research Gap:**  |  |
| --- | --- |

**Although the paper performs strong traf** **c monitoring and con** **ict analysis, it mainly focuses on traf** **c metrics and vehicle behavior. It does not fully create a complete accident prediction system combining multiple factors like:** 

|  | **Roadside obstacles**  |
| --- | --- |
|  | **Tree density**  |
|  | **Sharp curves**  |
|  | **Junction geometry**  |
|  | **Pedestrian risk**  |
|  | **Real-time accident warning**  |

**This gap can be a key point that may be addressed in our proposed project.** 

### RESEARCH PAPER – 3 

**Title:** 

**Real-Time Vehicle Detection and Urban Traf** **c Behavior Analysis Based on UAV Traf** **c Videos on Mobile Devices (Source: arXvi preprint)** 

**Authors:** 

**Yuan Zhu, Yanqiang Wang, Yadong An, Hong Yang, and Yiming Pan** 

**Main Objective:** 

**The main objective of this paper is to build a real-time vehicle detection and traf** **c behavior analysis system using UAV/drone traf** **c videos on a mobile device. The paper focuses on collecting live drone video, detecting vehicles, tracking them, calculating traf** **c parameters, and visualizing traf** **c behavior in real time.** 

**Methodology Used:** 

**The authors combined drone technology, deep learning, and mobile app development.** 

**They used:** 

 **UAV/drone video for traf** **c data collection** 

 **YOLOv8 for vehicle detection** 

 **SORT algorithm for multi-object vehicle tracking** 

 **iOS mobile platform** 

 **DJI SDK for drone control and video stream acquisition** 

 **CoreML and Vision framework for model deployment** 

 **Real-time calculation of speed, acceleration, direction, lane-changing behavior, and vehicle count** 

**The system was designed to work directly on mobile devices such as iPad/iPhone, rather than depending only on a server or desktop computer.** 

**Dataset / Input Data:** 

**The input data was real-time UAV traf** **c video captured using a drone.** 

**Important experiment details:** 

 **Drone used: DJI Mavic Mini** 

 **Mobile device used: iPad Pro 2020** 

 **Total real-** **ight experiment time: about 62 minutes 39 seconds** 

 **Flights were conducted in normal weather conditions, mild wind, and daytime** 

 **The system processed live drone video for real-time detection and analysis** 

**Key Findings:** 

 **Vehicle detection achieved 98.27% precision** 

 **Recall rate was 87.93%** 

 **F1-score was 92.85%** 

**(F1-score is a machine learning performance measure that shows the overall detection quality of a model.)** 

 **The system could run at about 30 frames per second** 

 **It could detect and track vehicles in real time from UAV video** 

 **It calculated micro traf** **c parameters such as speed, acceleration, and direction** 

 **It also calculated macro traf** **c parameters such as vehicle count, total vehicles, and traf** **c ow direction** 

 **The system provided real-time visualization to understand congestion and traf** **c movement patterns** 

**Limitations / Research Gap:** 

**The paper mainly focuses on real-time vehicle detection and traf** **c behavior analysis. It does not fully predict accidents or combine multiple risk factors like:** 

 **Tree density** 

 **Roadside obstacles** 

 **Sharp curves** 

 **Junction risk level** 

 **Pedestrian con** **ict** 

 **Accident probability prediction** 

**Also, the authors mention that performance may be affected by communication delay between UAV and mobile device, bad weather, rain, snow, and low-light conditions.** 

### RESEARCH PAPER – 4 

**Title:** 

**UAV-Based Intelligent Traf** **c Surveillance System: Real-Time Vehicle Detection, Classi** **cation, Tracking, and Behavioral Analysis (Source: arXvi preprint)** 

**Authors:** 

**Ali Khanpour, Tianyi Wang, Afra Vahidi-Shams, Wim Ectors, Farzam Nakhaie, Amirhossein Taheri, and Christian Claudel** 

**Main Objective:** 

**The main objective of this paper is to develop a UAV-based intelligent traf** **c surveillance system that can detect, classify, track, and analyze vehicle behavior in real urban traf** **c environments.** 

**The paper aims to overcome the limitations of xed cameras and road sensors, which have limited coverage and poor exibility.** 

**Methodology Used:** 

**The system uses UAV aerial video and computer vision techniques.** 

**Main techniques used:** 

 **UAV-based aerial image/video collection** 

 **Multi-scale template matching for detecting vehicles of different sizes** 

 **Multi-angle template matching for detecting rotated vehicles** 

 **Non-maximum suppression to remove duplicate detections** 

 **Kalman ltering for vehicle tracking (A Kalman lter is a mathematical algorithm used in vehicle detection and tracking to estimate the position, speed, and trajectory of a vehicle).** 

 **Homography-based calibration for speed estimation** 

 **Geofencing, motion ltering, and trajectory deviation analysis for violation detection** 

 **Heatmaps and traf** **c count visualization for congestion analysis** 

**Dataset / Input Data:** 

**The paper used real UAV aerial footage collected from urban traf** **c environments.** 

**Important details:** 

 **UAV used: DJI Air 2S** 

 **Approximate altitude: 200 meters** 

 **Data collected from intersections, roundabouts, and urban road networks** 

 **Camera quality: high-resolution aerial video** 

 **The system analyzed ve vehicle categories:** 

1. **Motorcycles** 

<div></div>

1. **Taxis** 

<div></div>

1. **Private cars** 

<div></div>

1. **Pickups** 

<div></div>

1. **Buses** 

**Key Findings:** 

 **Detection precision: 91.8%** 

 **F1-score: 90.5%** 

 **Tracking performance:** 

1. **MOTA: 92.1% (Multiple Object Tracking Accuracy)** 

<div></div>

1. **MOTP: 93.7% (Multiple Object Tracking Precision)** 

 **The system successfully classi** **ed ve vehicle types.** 

 **It detected traf** **c violations such as:** 

1. **Unsafe lane changes** 

<div></div>

1. **Illegal double parking** 

<div></div>

1. **Crosswalk obstruction** 

 **It estimated vehicle density across road segments.** 

 **It generated heatmaps for congestion modeling.** 

 **It supported origin-destination tracking and movement direction logging.** 

 **It found that private cars were the most common vehicle type in the studied areas.** 

**Limitations / Research Gap:** 

**The paper mainly focuses on traf** **c surveillance and violation detection. It does not fully develop a complete accident prediction system using multiple risk factors such as:** 

 **Tree density** 

 **Roadside obstacles** 

 **Sharp curves** 

 **Junction geometry** 

 **Pedestrian risk** 

 **Weather or visibility conditions** 

**The paper also mentions some technical limitations:** 

 **Reduced recall in dense traf** **c/occlusion cases** 

 **Misclassi** **cation between similar vehicles, such as pickups and private cars** 

 **Tracking drift for very fast vehicles** 

### RESEARCH PAPER – 5 

**Title:** 

**A Model for Infrastructure Detection along Highways Based on Remote Sensing Images from UAVs (Source: MDPI Sensors)** 

**Authors / Year:** 

**Xian Jiang, Qing Cui, Chongguo Wang, Fan Wang, Yingxiang Zhao, Yongjie Hou, Rujun Zhuang, Yunfei Mei, and Gang Shi, 2023** 

**Journal:** 

**Sensors** 

**Main Objective:** 

**The main objective of this paper is to detect and classify highway infrastructure objects using UAV/drone remote sensing images. The paper focuses on identifying road-side infrastructure such as traf** **c signs, guardrails, culverts, milestones, monitoring facilities, and other highway objects.** 

**Methodology Used:** 

**The authors proposed an improved object detection model called MSA-CenterNet.** 

**Main techniques used:** 

 **UAV-based remote sensing images** 

 **CenterNet object detection model** 

 **ResNet50 backbone network** 

 **Multi-scale feature fusion** 

 **Attention mechanism** 

 **Small-object detection improvement** 

 **Manual image annotation for creating the dataset** 

**The model was designed especially for UAV images where objects may appear very small, tilted, partially hidden, or mixed with complex backgrounds.** 

**Dataset / Input Data:** 

**The authors created their own highway infrastructure dataset using UAV photography.** 

**The dataset included highway-side infrastructure objects such as:** 

 **Culverts** 

|  | **Alarm posts**  |
| --- | --- |
|  | **Traf** **c signs**  |
|  | **Isolated gates**  |
|  | **Milestones**  |
|  | **Kerb signs**  |
|  | **Portal frames**  |
|  | **Monitoring facilities**  |
| **Because there was no large public dataset for this task, the authors manually**  | **ltered and**  |

**annotated UAV images.** 

**Key Findings:** 

 **The proposed model achieved 86.7% mAP (mean Average Precision).** 

 **It improved performance by 3.1% compared to the baseline CenterNet model (base detection model that author improved to detect highway infrastructure from drone images).** 

 **It performed better overall than SSD, Faster R-CNN, RetinaNet, and YOLOv5.** 

 **The model showed strong performance for small objects such as alarm posts, milestones, and traf** **c signs.** 

 **The paper proved that UAV images can be used for automatic detection and classi** **cation of road infrastructure.** 

**Limitations / Research Gap:** 

**This paper focuses mainly on highway infrastructure detection, not traf** **c monitoring or accident prediction. It does not analyse vehicle movement, traf** **c density, junction behavior, or collision risk. Also, it is more highway-focused, while our project is junction-focused.** 

### Together, the above papers support our project in ve parts: 

1. **Drone-based traf** **c monitoring** 
2. **Junction/intersection traf** **c analysis** 
3. **Vehicle detection and tracking** 
4. **Traf** **c density and congestion analysis** 
5. **Road infrastructure/obstacle detection** 
6. **Risky driving behaviour and traf** **c con** **ict analysis** 
7. **Foundation for accident prediction using drone images** 
