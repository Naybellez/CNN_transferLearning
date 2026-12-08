# P4_trasnferLearning

Models are trained on the AntEye dataset for the Place Learning task. Model heads changed. models further trained on Direction Learning task. Does this improve the models average accuracy on the direction learning task compared to models only trained on this task.

 Python, py, Pytorch, WandB, sklearn, numpy, matplotlib, pickle.

 The source domain task (Place Learning) uses images from the AntEye dataset.
 The target domain task (Direction Learning) uses unwrapped rectangular panoramas which have been manually yaw rotated so that North is in the centre. 
 The AntEye dataset can be downloaded from Figshare: https://doi.org/10.6084/m9.figshare.30383653


To run the source domain script, run the following Bash command inside 'P1_Returns' folder.
Python3 main.py --GPU 0
Change simulation parameters such as the model to run, number of training epochs, batch size and more in the Settings0.py or Settings1.py files inside the 'Settings' foolder.
The supporting files contain the same functions as in  https://github.com/Naybellez/CNN_LocationClassification/tree/master. 
The key difference is that here ipynb files are not used.

To run the target domain script, run the same bash command but from within the 'loadEmUp' folder.
The code will read in weights held within pickle files from the first training step.
Simulation parameters will be read from the pickle file and used where possible, other parameters such as number of training epochs, batch size and others can be edited within the Settings scripts.
Settings folder also contains settings files for CAM creation.
The CAM code was written using the pytorch-grad-cam repo from jacobgil: https://github.com/jacobgil/pytorch-grad-cam
This code creates overlayed attention heatmaps ontop of the input image. The attention heatmap can help identify areas or features in an image that influence model predication. 

# Peak distance box plot. Results after target domain training
 <img width="446" height="206" alt="Transfer_peakDist" src="https://github.com/user-attachments/assets/edafff49-0c9c-4429-bd80-9e105f17b88e" />

 # Example of CAM images. Red vertical bar indicates North.
 <img width="336" height="318" alt="Transfer_CAM" src="https://github.com/user-attachments/assets/1937a469-da49-4355-a666-c781d7cec804" />

