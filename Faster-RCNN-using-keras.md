In these notes I will explain in detail how to create a model that performs an object recognition task. This will be done using the architecture known as Faster RCNN (see [the original arxiv paper](https://arxiv.org/abs/1506.01497)). Before we get started, I will explain the data set we will be using.

## Data set
The data set for this project can be found in [kaggle](https://www.kaggle.com/c/global-wheat-detection). It consists of 3423 RGB images of size 1024x1024 containing wheat fields. The objective is to train a model to be able to detect the spikes (the grain-bearing tips of the plant) in similar images. Each training image is accompanied with a list of bounding boxes that can be found in the train.csv file. Each bounding box corresponds to the location of a spike. As an example, here is one of the images with its bounding boxes

<img src="https://user-images.githubusercontent.com/31777294/88112438-ba3dc580-cb64-11ea-87fc-02599db708c3.png" width="256">

In order to increase performance during training we will resize all these images to 512x512.

## Faster RCNN architecture
Before diving into the details it is necessary to understand the general structure of Faster RCNN. It consists of three separate machine learning models acting in series as shown in this image

<img src="https://user-images.githubusercontent.com/31777294/88117387-d430d580-cb6f-11ea-8886-837160fff0d7.png" width="1024">

### CNN:
The first model is a convolutional neural network (CNN) that processes the incoming image into a set of feature maps that capture the locations of the different features in the image. Usually, Faster RCNN uses a pre-trained classifier like [VGG16](https://arxiv.org/abs/1409.1556). These models are trained to classify ~1000 classes of objects in a wide variety of images. Here we will not make use of a pre-trained model. We will construct our own 2-class CNN that classifies imagines containing a spike and images containing background.

### RPN:
The second model is a region proposal network (RPN) that takes these feature maps and returns some regions of interests where it is likely that an object in the image is located. The way this is done is by placing a set of "anchors" at each point in the feature map. Each anchor corresponds to a region in the original image and it is determined by four numbers, which are the coordinates of the upper left corner and the lower bottom corner. The Network returns two different outputs; A score for each anchor that meassures the likelyhood of the anchor containing an object, and a set of four numbers for each anchor indicating how the region should be modify to better contain a spike. 
### R-CNN
Lastly, the "region based convolutional neural net" (R-CNN) takes the highest rated regions proposed by the RPN (known as Regions of Interest - RoIs) and returns the likelihood of them containing a spike, and how the region has to be modified in order for it to capture the spike better.

Having discussed the general strategy, lets dive into the details of each of these networks, starting with the CNN

# CNN
In this section I will explain the construction of a convolutional neural net that classifies images into two categories: spike vs background. In order to be able to train such network, we need images containing a spike (class 1) and images containing background (class 0). I will choose images of size 64x64, which are the average size of the spikes in the data set. An example of these two classes is

<img src="https://user-images.githubusercontent.com/31777294/88119885-8bc8e600-cb76-11ea-93c9-9cb2493320c7.png" width="256">

The code that extracts images like the ones above from the training data can be found in **data_gen.py**. In order to generate images containing spikes, the code scans all training images and snips a 64x64 window centered at the center of each bounding box. In order to generate background samples, it looks for 64x64 windows that do not intersect with any bounding box in the image. 

```Python
# Resize image to 512x512
original_image_size = 1024
r=2
image_size = round(original_image_size/r)

# Size of each snip
target_size = 64

# Initialize training data
x_full = []
y_full = []
x_empty = []
y_empty = []

for image_name in training_files:
    image = Image.open("train\\"+image_name).resize((image_size ,image_size ), Image.NEAREST)
    data =  asarray(image)
    # The bounding boxes are entry number 3 in each row in the csv file. The name is entry 0
    bboxes = [row[3] for row in csv_data.values if row[0] == image_name.replace('.jpg','')]
    # Generate snips with spikes
    for bbox in bboxes:
        snip_X_min = round(bbox[0]+round(bbox[2]/2)-target_size/2)
        snip_Y_min = round(bbox[1]+round(bbox[3]/2)-target_size/2)
        if (snip_Y_min>=0) and (snip_Y_min+target_size<=image_size) and (snip_X_min>=0) and (snip_X_min+target_size<=image_size):
            snip = data[snip_Y_min:snip_Y_min+target_size,snip_X_min:snip_X_min+target_size,:]
            x_full.append(snip)
            y_full.append(1)
            del snip
    # Generate snips with background
    for c_X, c_Y in itertools.product(range(round(image_size/target_size)),range(round(image_size/target_size))):
        if no_intersect(c_X,c_Y,bboxes):
            snip_X_min = c_X*target_size
            snip_Y_min = c_Y*target_size
            snip = data[snip_Y_min:snip_Y_min+target_size,snip_X_min:snip_X_min+target_size,:]
            x_empty.append(snip)
            y_empty.append(0)
            del snip
```
The lists x_full and x_empty contain the regions of all images containing a spike or background. y_full and y_empty are the labels attributed to each class. We now select an equal amount of samples from each list and randomly mix them together. This generates a set of training samples with the same amount of spikes and background samples. The part of the code that does this reads
```Python
size = min(12000, len(y_full), len(y_empty))

# Resize
x_full, y_full = zip(*random.sample(list(zip(x_full, y_full)), size ))
x_empty, y_empty = zip(*random.sample(list(zip(x_empty, y_empty)), size ))
x_train_list = itertools.chain(x_full, x_empty)
y_train_list = itertools.chain(y_full, y_empty)
x_train_list, y_train_list = zip(*random.sample(list(zip(x_train_list, y_train_list)),  int(2*size)  ))
```
The lists constructed here contain a huge amount of data. This will be an issue when constructing the CNN, so we will save each element of the training data in our hard drive in separate files, and we will keep track of where we save that data with a new array containing the file names. This will allow us to call the data in batches.
```Python
# Define parameters to split between train and test data
data_size = len(x_train_list)
train_split = int(round(0.8*data_size))

# Store train data and their file names
file_names_train = []
y_train = []
for counter in range(0,train_split):
    file_name = targetDIR+'data_'+str(counter)+'.npy'

    file_names_train.append(file_name)
    y_train.append(y_train_list[counter])

    save(file_name, x_train_list[counter])

file_names_test = []
y_test = []
for counter in range(train_split+1,data_size-1):
    file_name = targetDIR+'data_'+str(counter)+'.npy'

    file_names_test.append(file_name)
    y_test.append(y_train_list[counter])

    save(file_name, x_train_list[counter])

save(targetDIR+'y_train.npy',y_train)
save(targetDIR+'y_test.npy',y_test)
save(targetDIR+'file_names_train.npy',file_names_train)
save(targetDIR+'file_names_test.npy',file_names_test)
```
As can be seen, we have also decided to split this data into training data which we will use to train our CNN, and test data that we will use to verify the model. 

Having training and test data at hand, we are ready to construct and train our CNN. The code can be found in **CNN.py**. The structure of the network is summarized in the following image

<img src="https://user-images.githubusercontent.com/31777294/88123311-7c01cf80-cb7f-11ea-88ff-2a0645cecde1.png" width="512">

We start with a 64x64x3 image and convolute it with 16 3x3 filters and ReLU activation. We then add a batch normalization layer, a MaxPool layer that divides the size of the output by 2, and a dropout layer. At each new depth level, we perform a convolution by twice the amount of filters and ReLU, and we again perform batch normalization + MaxPool + dropout. We finish with a flatten layer and a dense layer of size 2 whose outcome are the probabilities for the image being a spike or background. The code for the model using keras is very simple
```Python
# Creating model
model=Sequential()
#First layer - Convolutional, Normalization, pooling, and dropout
model.add(Conv2D(16, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay), input_shape=sample_image.shape))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#Second layer - Convolutional, Normalization, pooling, and dropout. 
model.add(Conv2D(32, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#Third layer - Convolutional, Normalization, pooling, and dropout. 
model.add(Conv2D(64, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#Fourth layer - Convolutional, Normalization, pooling, and dropout. 
model.add(Conv2D(128, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#Fifth layer - Convolutional, Normalization, pooling, and dropout. 
model.add(Conv2D(256, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#Sixth layer - Convolutional, Normalization, pooling, and dropout. 
model.add(Conv2D(512, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#Seventh layer - Convolutional, Normalization, pooling, and dropout. 
model.add(Conv2D(1024, (3,3), padding='same',  activation="relu", kernel_regularizer=regularizers.l2(weight_decay)))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.2))

#last layer is flatten + Dense
model.add(Flatten())
model.add(Dense(number_classes, activation='softmax'))

model.compile(loss='binary_crossentropy', optimizer=keras.optimizers.RMSprop(lr=0.001,decay=1e-6), metrics=['accuracy'])
```

