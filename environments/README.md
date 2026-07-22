This part contains the conda environments.

stardist requires tensorflow-cpu, and therefore we used a different environment for it.

We use cellpose for QPI image for segmentation, and stardist for DAPI image segmentation, 
since stardist is better at separating the dense signals and identifies nucleus better in the DAPI images.

For creating the environment for palom and cellpose on the campus cluster, we run the following command:
> module load anaconda3
> conda create -n palom python=3.10 -y
> conda activate palom
> pip install -r requirements_palom_with_cellpose.txt     --extra-index-url https://download.pytorch.org/whl/cpu


For creating the environment for stardist on the campus cluster, we run the following command:
> module load anaconda3
> conda create -n stardist python=3.10
> conda activate stardist
> pip install -r requirements_stardist.txt



