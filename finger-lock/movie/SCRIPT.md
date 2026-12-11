# Voice-over script

The video is silent. The captions on screen give the general idea; the **Say** line under each timestamp is the more technical version to read aloud. Each step is timed for about 3 words per second plus a 0.5 second pause, so it assumes a fast speaker. If you read slower, slow the video in your editor instead of cutting lines.

## 1. The goal

**0:00.0** (10 s)  
**Say:** This is a lock that opens when you hold up the right three finger counts under a camera. A servo moves the latch when the code matches.  
*Caption on screen:* Show a number of fingers to a camera. The right three numbers open the lock.

**0:09.5** (9 s)  
**Say:** Each frame goes into a neural network that classifies it into six classes: no hand, or one through five fingers. The highest probability is the answer.  
*Caption on screen:* A neural network looks at each frame and picks one of six answers: no hand, 1, 2, 3, 4, or 5.

**0:18.7** (10 s)  
**Say:** The code is three numbers from one to five. The lock reads them one at a time from the network's answers and compares them to the stored code.  
*Caption on screen:* The code is three numbers. If all three match, the servo moves the latch.


## 2. The input

**0:28.5** (9 s)  
**Say:** The camera is fixed, so I crop a fixed square from the 640 by 480 frame. The hand then appears at the same scale every time.  
*Caption on screen:* The camera is fixed, so each frame is cropped to the plate.

**0:37.7** (10 s)  
**Say:** I convert to grayscale, which replaces three color values per pixel with one brightness value. The network sees hand shape against the dark plate, not skin color.  
*Caption on screen:* The crop is converted to grayscale, so skin color matters less.

**0:47.2** (11 s)  
**Say:** Then I resize to 64 by 64, a grid of 4,096 numbers from 0 to 255. Inside the model, each image is standardized: subtract the mean, divide by the standard deviation.  
*Caption on screen:* Then it is resized to 64 by 64 pixels. Each pixel is a number from 0 to 255.


## 3. Convolution

**0:58.0** (9 s)  
**Say:** Convolution uses filters, which are small grids of weights. This example is three by three; the first layer of the real network uses five by five.  
*Caption on screen:* A convolution layer uses a small grid of weights called a filter.

**1:07.2** (8 s)  
**Say:** Place the filter over a patch, multiply each weight by the pixel under it, and sum the nine products. That is a dot product.  
*Caption on screen:* Place the filter on the image, multiply by the pixels under it, and add.

**1:15.7** (11 s)  
**Say:** Slide the filter one pixel and repeat. Each output value says how strongly the pattern appears at that position. Five by five input, three by three filter, three by three output.  
*Caption on screen:* Slide the filter one pixel and repeat to fill the output.

**1:26.5** (10 s)  
**Say:** These weights are negative on the left and positive on the right, so the filter responds to a dark-to-bright edge. The output is large where that edge appears.  
*Caption on screen:* The output is large where the image matches the filter's pattern.

**1:36.3** (9 s)  
**Say:** Each filter has its own weights and makes its own map. The first layer has eight filters. The weights are learned, and shared across every position.  
*Caption on screen:* Each filter has its own weights, so 8 filters give 8 output maps.


## 4. ReLU

**1:45.5** (9 s)  
**Say:** ReLU outputs the maximum of zero and the input. Negatives become zero, positives pass through. Its slope is one for positive inputs and zero for negative.  
*Caption on screen:* ReLU sets every negative value to zero and keeps the positive values.

**1:54.7** (8 s)  
**Say:** A convolution is linear, and a linear function of a linear function is still linear. Without ReLU between layers, many layers would equal one.  
*Caption on screen:* Without ReLU, stacked layers collapse into one linear layer.


## 5. Pooling

**2:03.2** (8 s)  
**Say:** Max pooling splits each map into non-overlapping two by two blocks and keeps the largest value in each. Height and width are halved.  
*Caption on screen:* Max pooling keeps the largest value in each 2 by 2 block.

**2:11.3** (10 s)  
**Say:** 64 by 64 becomes 32 by 32, a quarter of the values, so later layers need less computation. A feature that shifts a pixel often keeps the same maximum.  
*Caption on screen:* This shrinks the maps and makes the output less sensitive to small shifts.


## 6. The network

**2:21.5** (8 s)  
**Say:** The network has three blocks: convolution, batch normalization, ReLU, then max pooling. Batch normalization rescales each channel during training for stability.  
*Caption on screen:* Three blocks: convolution, then ReLU, then max pooling.

**2:29.0** (10 s)  
**Say:** Width is channels per layer: 8, 16, 32. Depth is layers with learned weights: three convolution layers plus one linear layer, so four. Total: 11,510 trainable values.  
*Caption on screen:* Widths of 8, 16 and 32 channels. With the final linear layer, the depth is four.

**2:38.5** (8 s)  
**Say:** This is the real output of the first block on one of my images. Each map highlights different edges and orientations.  
*Caption on screen:* First-block output on one of my images. Each map responds to different edges.

**2:46.0** (10 s)  
**Say:** Each block's output is averaged to four by four per channel and concatenated: 128, 256 and 512 values, 896 total. Fine detail and overall shape reach the classifier together.  
*Caption on screen:* The three blocks' outputs are averaged to 4 by 4 and joined into 896 numbers.

**2:56.2** (10 s)  
**Say:** A linear layer turns the 896 numbers into six scores. Softmax exponentiates each score and divides by the sum, so the outputs are positive and add to one.  
*Caption on screen:* A linear layer gives six scores, and softmax turns them into probabilities.


## 7. The loss

**3:06.0** (8 s)  
**Say:** Training needs one number for how wrong the network is. For classification I use cross-entropy loss, and training adjusts the weights to minimize it.  
*Caption on screen:* Training needs one number for how wrong the network is: the loss.

**3:14.5** (10 s)  
**Say:** Cross-entropy is the negative natural log of the probability given to the correct class: near zero when that probability is near one, and growing fast as it approaches zero.  
*Caption on screen:* Cross-entropy is the negative log of the probability given to the correct class.

**3:24.7** (10 s)  
**Say:** Untrained, each class gets one sixth, so the loss is the negative log of one sixth: 1.79. After training, this image's correct class gets 0.99, so the loss is 0.01.  
*Caption on screen:* Before training the loss is 1.79. After training, on this image, it is 0.01.


## 8. Learning

**3:35.2** (8 s)  
**Say:** To lower the loss I need the gradient: how the loss changes when each weight changes. With 11,510 weights, that is 11,510 partial derivatives.  
*Caption on screen:* To improve the weights, we need to know how the loss changes with each weight.

**3:43.7** (9 s)  
**Say:** Backpropagation gets all of them with the chain rule, working backward from the loss and reusing each layer's result. PyTorch does this with loss dot backward.  
*Caption on screen:* Backpropagation finds this by working backward from the loss through each layer.

**3:52.8** (8 s)  
**Say:** Gradient descent updates each weight: new equals old minus learning rate times gradient. A positive gradient lowers the weight; a negative one raises it.  
*Caption on screen:* Gradient descent moves each weight a small step downhill.

**4:01.3** (10 s)  
**Say:** On this loss curve, each step is proportional to the slope, so steps shrink near the minimum. The real network repeats this for 40 epochs of batches of 64.  
*Caption on screen:* Repeating this moves the weights toward values with low loss.

**4:11.5** (10 s)  
**Say:** I used AdamW. It scales each weight's step using running averages of its gradient and squared gradient, and adds weight decay. The learning rate rises, then decays.  
*Caption on screen:* I used AdamW, which sets the step size for each weight.


## 9. More data

**4:21.0** (10 s)  
**Say:** Each time an image is used, it is randomly rotated up to 20 degrees, shifted and zoomed up to 15 percent, mirrored, and given random brightness, contrast and noise.  
*Caption on screen:* Training images are rotated, shifted, zoomed and mirrored at random.

**4:31.2** (8 s)  
**Say:** Every epoch shows each image four times, differently transformed. The network cannot memorize single frames and handles hands that are shifted or rotated.  
*Caption on screen:* This gives the network many variations of each hand position.

**4:39.3** (10 s)  
**Say:** About 20 percent of recordings are held out and never trained on, so accuracy estimates performance on new images. I split by recording because frames within one are nearly identical.  
*Caption on screen:* 20% of recordings are held out to test on images the network has not seen.


## 10. The lock

**4:49.8** (10 s)  
**Say:** The network runs on every frame. A number is accepted when one class has at least 80 percent probability for eight consecutive frames, which filters out single-frame errors.  
*Caption on screen:* A number counts when the network gives the same answer for 8 frames in a row.

**4:59.7** (9 s)  
**Say:** After a number is accepted, the lock waits for four frames of the no-hand class. Otherwise one held pose would enter the same number three times.  
*Caption on screen:* Then the hand has to leave the plate before the next number counts.

**5:08.8** (10 s)  
**Say:** After three numbers, the lock compares them to the code. On a match, the microcontroller moves the servo on pin 2 to unlatch the door for eight seconds.  
*Caption on screen:* If the three numbers match the code, the servo unlatches the door.

**5:18.7** (11 s)  
**Say:** I trained on a laptop and exported the weights. For the UnoQ, I fold batch normalization into the convolution weights and run the forward pass in NumPy, matching PyTorch within a millionth.  
*Caption on screen:* The model is trained on a laptop. The UnoQ runs it with the same camera.


Total length: 5:32.3
