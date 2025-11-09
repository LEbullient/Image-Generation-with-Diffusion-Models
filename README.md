# Image Generation with Diffusion Models
This is the repository for image generation with DDPM and DDIM. Please click [this link](https://docs.google.com/presentation/d/1hvJTxwLJPOLekcOxziF-u4kuIUimPXTbSjdEWVeLHX4/edit?usp=sharing) for more details of this project.


## Installation
You can run the following commands to install all the packages:

```sh
pip install -r requirement.txt
```

## Run
Before running inference, you should run the following commands to download the required checkpoints and dataset.
```
bash download_ckpt.sh
bash get_dataset.sh
```

In this project, there are 3 commands you can use.
#### 1.
```
bash 1_number_generation.sh <output_folder>
```
This generate 500 numbers in MNIST-M style (even numbers) and SVHN sytle (odd numbers). 

#### 2.
```
bash 2_face_generation.sh $1 $2 $3

$1: path to the directory of predefined noises
$2: path to the directory for your 10 generated images
$3: path to the pretrained model weight
```
This generate 10 faces.

#### 3.
```
bash hw2_3.sh $1 $2 $3
$1: path to the json file containing the conditions
$2: path to the input image conditions folder
$3: path to the output folder
```
This generates images under specific conditions.