This part contains the conda environments.

stardist requires tensorflow-cpu, and therefore we used a different environment for it.

We use cellpose for QPI image for segmentation, and stardist for DAPI image segmentation, 
since stardist is better at separating the dense signals and identifies nucleus better in the DAPI images.



