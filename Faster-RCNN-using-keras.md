In these notes I will explain in detail how to create a model that performs an object recognition task. This will be done using the architecture known as Faster RCNN (see [the original arxiv paper](https://arxiv.org/abs/1506.01497)). Before we get started, I will explain the data set we will be using.

### Data set
The data set for this project can be found in [kaggle](https://www.kaggle.com/c/global-wheat-detection). It consists of 3423 RGB images of size 1024x1024 containing wheat fields. The objective is to train a model to be able to detect the spikes (the grain-bearing tips of the plant) in similar images. Each training image is accompanied with a list of bounding boxes that can be found in the train.csv file. Each bounding box corresponds to the location of a spike. As an example, here is one of the images with its bounding boxes
<img src="https://user-images.githubusercontent.com/31777294/88112438-ba3dc580-cb64-11ea-87fc-02599db708c3.png" width="256" class="center">
In order to increase performance during training we will resize all these images to 512x512.

### Faster RCNN architecture
Faster RCNN consists on three separate machine learning models acting in series. 

The first model is a convolutional neural network (CNN) that processes the incoming image into a set of feature maps that capture the locations of the different features in the image. The second model is a region proposal network (RPN) that takes these feature maps and returns some regions of interests where it is likely that an object in the image is located. Lastly, the "region based convolutional neural net" (R-CNN) takes each of these regions of interest and returns the likelihood of them containing a spike, and how the region has to be modified in order for it to capture the spike better.
