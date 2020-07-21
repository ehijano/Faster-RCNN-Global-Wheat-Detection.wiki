In these notes I will explain in detail how to create a model that performs an object recognition task. This will be done using the architecture known as Faster RCNN (see [the original arxiv paper](https://arxiv.org/abs/1506.01497)). Before we get started, I will explain the data set we will be using.

### Data set
The data set for this project can be found in [kaggle](https://www.kaggle.com/c/global-wheat-detection). It consists on 3423 color images of size 1024x1024 containing wheat fields. The objective is to train a model to be able to detect the spikes (the grain-bearing tips of the plant) in similar images. As an example, the images look like this 

<img src="https://user-images.githubusercontent.com/31777294/88111438-bf9a1080-cb62-11ea-87f3-94e7d28fe1ae.png" width="256" class="center">

Each training image is accompanied with a list of bounding boxes that can be found in the train.csv file. Each bounding box corresponds to the location of a spike. For the image above, the bounding boxes can be plotted as follows

