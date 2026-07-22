# CDI-segmentation-registration-prediction
This repository is to store code for our CDI project of cancer cell image processing. We will overlay fluorescence images and phase images to build data set that could predict biomarkers from QPI images, instead of the traditional H&amp;E images

## Data set
We have a set of 9-cycle pre-registered images, but registration is not very precise locally. The antibodies for the fluorescence images are different in each cycle. It is essential to align the different antibodies together to identify co-localization features that can be associated with specific tissues shown in the QPI phase images. 

## Methods
### Coarse method for registration correction
- calculate affine matrix between the QPI phase images of each cycle
- apply the affine matrix on the fluorescence images in the same cycle
- combine the biomarkers and generate a combined image for downstream analysis

### Finer method with biological implications for registration correction
Given that in the community, there are open-source softwares that:
- predicts H&E staining from phase images
- predicts biomarkers (including fluorescence signals) from H&E stains
- processes H&E stains and identify biological implications

We will try to train a model that start directly from phase images and predict biomarkers. It will be like the following:
- predict H&E staining from phase images
- predict both biomarkers and biological implications
- based on the current biological implication - biomarker association of priori biology knowledge, verify the biomarker prediction
- with the biomarker prediction, derive predicted biomarker colocalization
- use the predicted colocalization, find the most probable fluoresence image registration scheme
- improve fluorescence image registration and verify with visual check
- develop fluorescence image registration scores and baselines that can efficiently turn the coarse method as a training process
