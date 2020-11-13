# Partial Convolutions for Image Inpainting using PyTorch 

We have made a PyTorch implementation of "Image Inpainting for Irregular Holes Using Partial Convolutions", [https://arxiv.org/abs/1804.07723](https://arxiv.org/abs/1804.07723) by Guilin Liu, Fitsum A. Reda, Kevin J. Shih, Ting-Chun Wang, Andrew Tao, and Bryan Catanzaro from NVIDIA.

## What are Partial Convolutions?
In simple words, given a binary mask, we are masking and renormalizing our convolution which tries to find the missing data. Next up, we have the mask-updation step which removes any masking where the partial convolution was able to operate. We keep doing this for multiple iterations till our mask shrinks away and we have our reconstructed image. 

Partial Convolution is defined as: <br>
<img src='https://raw.githubusercontent.com/MathiasGruber/PConv-Keras/master/data/images/eq1.PNG' />

W = Kernel weight <br>
X = Feature values for the current sliding window <br>
M = Binary mask corresponding to X <br>
⊙ = Element wise multiplication <br>
1 = Matrix with all elements as ‘1’ and dimension equal to that of ‘M’ <br>
b = bias <br>

From this equation, you can see that the results of the partial convolution only depend on the valid input values (as X ⦿ M). sum(1)/sum(M) is a scaling factor to adjust the results as the number of valid input values for each convolution is varying.

Update the binary mask after each partial convolutional layer. The proposed rule to update the binary mask is quite easy. If the result of the current convolution is conditioned on at least one valid input value, the corresponding location will be regarded as valid for the next partial convolutional layer.

<img src='https://raw.githubusercontent.com/MathiasGruber/PConv-Keras/master/data/images/eq2.PNG' />

When we perform more and more partial convolutions, the binary mask will be eventually updated to have all ones. This means that we can control the information to be passed inside the network regardless of the size and the shape of the missing regions.

## UNet Architecture
The architecture essentially it's based on a UNet-like structure, where all normal convolutional layers are replaced with partial convolutional layers, accompanied with skip links.As the architecture is long, minute details are further required in the later layers in order to produce better results. This information is transferred by concatenating Image and Mask from the nth encoder layer with the equivalent decoder layer. ReLU is used in the encoding stage and LeakyReLU with alpha = 0.2 is used between all decoding layers. 

<img src='https://raw.githubusercontent.com/MathiasGruber/PConv-Keras/master/data/images/architecture.png' />

### VGG16 model for feature extraction
The authors of the paper used PyTorch to implement the model. The VGG16 model was chosen for feature extraction. The [VGG16 model in PyTorch](https://pytorch.org/docs/stable/torchvision/models.html) was trained with the following image pre-processing:
1. Divide the image by 255,
2. Subtract [0.485, 0.456, 0.406] from the RGB channels, respectively,
3. Divide the RGB channels by [0.229, 0.224, 0.225], respectively.

## Loss Functions
In total, there are 4 loss terms in their final loss function, namely L1 loss, Perceptual loss, Style loss, and TV loss.

### L1 loss (per-pixel loss)
This loss is for ensuring the pixel-wise reconstruction accuracy.
<img src='https://miro.medium.com/max/1041/1*T-BVojA3hC8m6EYGHN6bhg.png' />
where I_out and I_gt are the output of the network and the ground truth respectively. M is the binary mask, 0 for holes, and 1 for valid pixels. N_I_gt is the total number of pixel values in an image, which equals C×H×W, C is the channel size (3 for RGB image), H and W are the height and width of the image I_gt. You can see that L_hole and L_valid are the L1 loss of the hole pixels and valid pixels respectively.

### Perceptual loss (VGG loss)
<img src='https://miro.medium.com/max/1041/1*BrICkngmT0zuac0aY3I3iA.png' />
The perceptual loss is proposed by Gatys et al. [2] and we have introduced this loss previously. Simply speaking, we want the filled image and the ground truth image to have similar feature representations computed by a pre-trained network like VGG-16. Specifically, we feed the ground truth image and the filled image to a pre-trained VGG-16 to extract features. Then, we calculate the L1 distance between their feature values at all or several layers.
For the above equation, I_comp is the same as I_out except the valid pixels are directly replaced by the ground truth pixels. Ψ^I_p is the feature maps of the p-th layer computed by a pre-trained VGG-16 given the input I. N_Ψ^I_p is the number of elements in Ψ^I_p. According to Gatys et al. [2], this perceptual is small when the completed image is semantically close to its ground truth image. Perhaps, it is because deeper layers (higher level) provide more semantic information of an image and similar high-level feature representations represent better semantic correctness of the completion. For readers’ information, VGG-16 pool1, pool2, and pool3 layers are used to compute the perceptual loss.

### Style loss
<img src='https://miro.medium.com/max/1041/1*XKv9fdOGYVkOWZx9_i137Q.png' />
Apart from the perceptual loss, the authors also adopt the style loss as shown in the above. You can see that the style loss is also computed using the feature maps given by a pre-trained VGG-16. This time, we first calculate the auto-correlation of each feature map and it is called Gram matrix in [2]. According to [2], the Gram matrix contains the style information of an image such as textures and colours. This is also the reason why this loss is named Style loss. Thus, we compute the L1 distance between the Gram matrices of the completed image and the ground truth image. Note that Ψ^I_p is with size of (H_p×W_p)×C_p and its Gram matrix is with shape of C_p×C_p. K_p is a normalizing factor which depends on the spatial size of the feature maps at p-th layer.

### Total Variation loss
The last loss term in their final loss function is the TV loss. We have talked about this loss in my previous posts. Simply speaking, this loss is adopted to ensure the smoothness of the completed images. This is also a common loss in many image processing tasks.
<img src='https://miro.medium.com/max/1041/1*ewRsFikIRrk87UPe43yuxg.png' />
where N_I_comp is the total number of pixel values in I_comp.

## Final Loss
<img src='https://raw.githubusercontent.com/MathiasGruber/PConv-Keras/master/data/images/eq7.PNG' />
This is the final loss function to train the proposed model. The hyper-parameters used to control the importance of each loss term are set based on experiments on 100 validation images. <br>
The use of style loss is necessary in the model to generate fine local textures. The employment of the perceptual loss can reduce the grid-shaped artifacts.

## Advantages of the approach 
* model can robustly handle holes of any shape, size location, or distance from the image
borders
* performance does not deteriorate catastrophically as holes increase in size
* Does not require expensive post-processing

## Limitations 
When the image contains complex structure, it is also difficult to complete the image with good visual quality.
<img src='https://miro.medium.com/max/1041/1*9Cu92ixQzK4g_biny42X-A.png' />