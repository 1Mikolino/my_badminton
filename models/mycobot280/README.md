# Elephant Robotics myCobot 280 M5

- [上游文件](https://github.com/elephantrobotics/mycobot_ros/tree/8a2347b5db17d46b4955546fa862c61b61bcc035/mycobot_description/urdf/mycobot_280_m5)来自 Elephant Robotics 的 mycobot_ros，保留了原始 URDF、纹理与仓库根目录的 [BSD 3-Clause 许可](LICENSE)。
- 在上游模型目录放一份上游根目录的 LICENSE，运行 `python tools/convert_m5_meshes.py <目录>` 可由 joint1…7.dae 重建 .msh。保留顶点、三角面和 UV，法线由 MuJoCo 重新生成。仅用机械臂本体，未加载外接 G_base。
- [厂商参数与关节限位](https://docs.elephantrobotics.com/docs/mycobot_280_m5_cn/1-ProductInformation/2.ProductParameter/2-ProductParameters.html)和 [DH 尺寸图](https://docs.elephantrobotics.com/docs/mycobot_280_m5_cn/resources/1-ProductInformation/2.ProductParameter/280DH.jpg)是法兰坐标的参照。URDF 的 J6 轴原点在 45.6 mm，DH 图的末端在 48.6 mm。仿真保持上游网格位置，沿轴另设 +3 mm 法兰参考点。旋转常数 1.5708 还原为 π/2。
- 关节速度上限采用 URDF 中的 2.7925268 rad/s。上游 effort=1000 且没有惯量，不能据此推断真机出力。详见仓库中的仿真假设。
