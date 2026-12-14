# CloudFlow V3 在线教学版
Mac 本地运行：进入解压目录，执行 `python3 -m venv .venv`、`source .venv/bin/activate`、`python -m pip install -r requirements.txt`、`python -m streamlit run app.py`。

部署：在 github.com 创建仓库，将本目录内容上传到仓库根目录（包括 demo_data 和 .streamlit，不上传 .venv）。访问 https://share.streamlit.io/，连接 GitHub，选择仓库、main 分支、app.py，部署并分享实际生成的网址。推荐 Python 3.11 或 3.12。

默认模拟数据；上传 HDF5 文件需文件名包含14位观测起始时间，至少2帧，最多12帧，单文件100 MB、总计200 MB，裁剪最大512×512。上传模式也可在本地使用。无任意服务器路径输入。临时文件随本次执行结束删除；不要上传敏感数据。公开部署仍需评估资源、并发和安全风险。

五种算法可多选；共同有效像元评价，GIF、CSV、NPZ 导出。固定运动场外推，不处理云团生消、地理配准或 HDF4。真实 FY4 数据和云端部署尚未验证；教学实现不是完整论文复现。
