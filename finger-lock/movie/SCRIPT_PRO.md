# Voice-over script (professional cut)

410 words, 2:41.2 total. Timed at 160 words per minute plus a short pause after each line. Each timestamp is when that line should start.

## 1. Overview

**0:00.0**  Finger Lock is a safe that opens for a three-number finger code.  
*On screen:* A safe that opens for a finger code

**0:04.7**  Each camera frame is preprocessed, classified by a convolutional neural network, and passed to lock logic that drives a servo.  
*On screen:* Camera, network, lock logic, servo


## 2. Input

**0:12.4**  The camera and crop are fixed, so scale stays constant.  
*On screen:* Fixed camera, fixed crop

**0:16.4**  Grayscale removes skin color, leaving hand shape against the black plate.  
*On screen:* Grayscale removes skin color

**0:20.7**  Images are resized to 64 by 64, then standardized by mean and standard deviation.  
*On screen:* 64 × 64, standardized


## 3. Convolution Block

**0:26.1**  Each block starts with a convolution. A filter is a small five-by-five grid of numbers. At every position on the image, each number is multiplied by the pixel under it, and the products are added into one value. Sliding the filter across the image makes a new image that is bright where the patch matches the filter, such as an edge.  
*On screen:* Convolution: a filter slides over the image

**0:49.2**  ReLU sets every negative value to zero. Without it, stacked layers would collapse into one simple calculation.  
*On screen:* ReLU adds nonlinearity

**0:55.8**  Max pooling keeps the largest value in each two-by-two block, so the image becomes half as wide and half as tall. A hand shifted by a pixel gives nearly the same result.  
*On screen:* Pooling shrinks the map


## 4. Architecture

**1:08.0**  The network repeats this block three times, with eight, sixteen, then thirty-two filters. Early blocks find small details such as edges. Later blocks combine them into larger shapes such as a whole finger.  
*On screen:* The block repeats three times

**1:20.5**  The outputs of all three blocks are averaged down to four by four and joined into one list of 896 numbers, so the final decision sees both details and overall shape.  
*On screen:* Details and overall shape, combined

**1:32.4**  A last layer turns that list into one score per class, and softmax converts the six scores into probabilities that add up to one. The network has 11,510 learned numbers in total.  
*On screen:* One probability per class


## 5. Training

**1:44.6**  Training minimizes cross-entropy, the negative log probability of the correct class: 1.79 before, 0.01 after, on this image.  
*On screen:* Cross-entropy measures the error

**1:51.5**  Backpropagation applies the chain rule from the loss backward to get every weight's gradient.  
*On screen:* Backpropagation gives the gradients

**1:57.0**  AdamW updates each weight against its gradient with a per-weight step size.  
*On screen:* Gradient descent updates the weights


## 6. Data

**2:01.7**  Random rotations, shifts, zooms and brightness changes create many variations of each pose.  
*On screen:* Augmentation multiplies the data

**2:06.7**  Validation uses four-second chunks of each recording that the network never trains on, since neighboring frames are nearly identical.  
*On screen:* Validate on unseen recordings


## 7. Lock Logic

**2:14.1**  A digit counts when one class holds at least 80 percent for three seconds.  
*On screen:* A digit needs a steady answer

**2:19.5**  The no-hand class must appear before the next digit.  
*On screen:* The hand must leave between digits

**2:23.1**  Three digits matching the code unlatch the servo.  
*On screen:* Match the code, unlatch the servo


## 8. Deployment

**2:27.6**  On the UnoQ, batch normalization is folded into the convolutions and inference runs in NumPy, matching PyTorch within a millionth.  
*On screen:* Trained on the laptop, run on the UnoQ

**2:35.3**  The same camera and crop feed it on the board.  
*On screen:* Same camera, same crop

