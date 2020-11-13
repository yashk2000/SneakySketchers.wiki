## Patch Match 
This method iteratively searches for the best fitting patches to fill in the holes. For each pixel of the original image, it computes the pairwise distance to obtain the nearest neighbor.<br> This method was able to produce smooth results in general.<br> However, PatchMatch is just **limited to image statistics and has no concept of visual semantics whereas we needed a semantically-aware approach.** 

<img src="https://miro.medium.com/max/857/1*FxbH2CfmYivuj7yhPa4Y8Q.png" align="center" />


## Image Inpainting using Deep learning models
Deep neural networks learn semantic priors and meaningful hidden representations in an end-to-end fashion. Then using convolutional neural networks, they replace the holes with a fixed value. Hence, there is a dependence on the initial hole values As a result, there is a lack of texture in the hole regions, obvious color contrasts, or artificial edge responses surrounding the hole. To these visual artifacts, these approaches use computationally expensive post-processing. These approaches also focus on rectangular-shaped holes that are often assumed to be center in the image. Rectangular holes limit the utility of these models and there are high chances of overfitting as well. 

<imag src="https://i.ibb.co/zVmdJ3C/rp-pc.jpg" align="center" />