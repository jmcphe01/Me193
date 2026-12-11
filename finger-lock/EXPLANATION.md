# Finger Lock: How It Works

## What it does

The lock is a safe with a camera at the top, pointed down at a black plate. The code is three numbers from 1 to 5. To open it, I press a button, the LEDs turn on, and I hold up that many fingers under the camera, one number at a time, taking my hand away between numbers. If the three numbers match the code, a servo moves the latch. If not, the latch stays closed.

A neural network decides how many fingers are showing. It was trained on a laptop with the same webcam that the UnoQ uses. The UnoQ only runs the finished model.

## The problem the network solves

Each camera frame goes in, and one of six answers comes out: no hand, 1, 2, 3, 4, or 5. This is classification, so the network outputs a score for each of the six classes instead of one number. The "no hand" class is needed so the lock can tell when a number has been entered and the hand has been removed.

## Preparing the image

- The frame is cropped to a square around the plate. The camera is fixed, so the plate is always in the same place.
- The crop is converted to grayscale. Skin color changes the color channels but changes the grayscale values much less than it changes the contrast between hand and plate.
- The crop is resized to 64×64 pixels. This keeps the network small enough to run on the UnoQ.
- Inside the network, each image is standardized: its mean is subtracted and it is divided by its standard deviation. This removes overall brightness differences between images.

## The network

The network has three convolution layers followed by one linear layer. Width is the number of channels in a layer, and depth is the number of layers. Here the widths are 8, 16 and 32 channels, and the depth is 4 layers with learned weights.

**Convolution.** A convolution layer slides a small grid of weights (a filter) across the image. At each position it multiplies the filter by the pixels under it and adds them up. One filter produces one output map, so a layer with 8 filters produces 8 maps. The same filter weights are used at every position, which means a filter that responds to an edge or a fingertip responds to it anywhere in the image. The first layer uses 5×5 filters and the next two use 3×3 filters. Later layers take the maps from earlier layers as input, so they can respond to combinations of earlier patterns, such as several fingertips next to each other.

**ReLU.** After each convolution, every value below zero is set to zero. Without this step, stacking layers would be equivalent to one linear operation. ReLU is what lets the layers represent more than a weighted sum of pixels.

**Pooling.** After each ReLU, max pooling takes each 2×2 block of values and keeps the largest. This halves the width and height of the maps (64 → 32 → 16 → 8). It reduces the amount of computation, and it makes the result less sensitive to a pattern shifting by a pixel or two.

**Combining the layers.** The output of each of the three blocks is averaged down to a 4×4 map per channel, and the three results are joined into one list of 896 numbers. The first block contributes small details, the second contributes mid-sized shapes, and the third contributes the overall layout of the hand. A final linear layer turns these 896 numbers into six scores, one per class. Softmax converts the scores into probabilities that add up to 1.

**Size.** The network has 11,510 trainable values in total.

## Training

**Loss.** The loss measures how wrong the network is on an example. I used cross-entropy loss, which is the negative logarithm of the probability the network gave to the correct class. It is small when that probability is close to 1 and grows quickly as it approaches 0.

**Backpropagation.** To improve the network, I need to know how the loss changes when each weight changes. Backpropagation computes this by applying the chain rule from the output back to the input. The loss depends on the output scores, the scores depend on the last layer's weights and on the earlier layers' outputs, and so on. Each layer passes the gradient back to the layer before it. PyTorch does this automatically for every weight.

**Gradient descent.** Each weight is moved a small step in the direction that lowers the loss: new weight = old weight − learning rate × gradient. This is repeated over many batches of 64 images. I used AdamW, a version of gradient descent that scales the step size for each weight based on the recent history of its gradients and adds a small penalty on large weights. The learning rate rises and then falls over the course of training. Training ran for 40 epochs, and the model from the epoch with the best validation accuracy was saved.

**Augmentation.** The collected images are copied and altered at random each time they are used: rotated up to 20°, shifted and zoomed up to 15%, mirrored, and changed slightly in brightness, contrast and noise. This gives the network many variations of each hand position, so it does not memorize the exact pixels of the recorded frames.

**Validation.** About 20% of the data is held out and not used for training. The network's accuracy on that data shows how it performs on images it has not seen. The held-out data is split by recording, not by single image, because consecutive frames from one recording are almost identical. Splitting by image would put near-copies of the training frames in the validation set and overstate the accuracy. The confusion matrix shows which classes get mistaken for which.

## The lock logic

The network runs on every frame. A number is accepted only when the network gives the same answer with at least 80% probability for 8 frames in a row. After that, the lock waits until the network reports "no hand" before it accepts the next number. This prevents one held pose from being counted as three numbers. If the three accepted numbers match the code, the servo unlatches for 8 seconds and then latches again. If 20 seconds pass without three numbers, the lock returns to waiting for the button.

## Moving it to the UnoQ

The model was trained with PyTorch on the laptop. The UnoQ runs the same calculations in NumPy, with the batch normalization layers merged into the convolution weights. I checked that the NumPy version gives the same answers as the PyTorch version on the training images. The same camera, crop position and lighting are used on both machines, because the model was trained on images made under those conditions. The UnoQ's microcontroller drives the servo, and a small web page on the board shows the live camera view and the network's current answer for debugging.

## Limits

- The model only works under the conditions it was trained on. A different camera position, a different light, or a different crop will reduce accuracy.
- Poses that look alike, such as 3 and 4, can be confused with each other. The confusion matrix shows where this happens, and those classes need more training images.
- The network was trained on a limited number of hands. Hands that look different from the training data may be classified less accurately.
