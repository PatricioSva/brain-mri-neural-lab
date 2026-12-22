# Brain MRI Neural Lab

An educational PyTorch project that classifies brain MRI slices into three
tumor categories: meningioma, glioma, and pituitary tumor. A Streamlit
interface lets users explore examples and predictions.

## Public demonstration

[Open the interactive demo](https://patriciosva-brain-mri.streamlit.app/) · [Explore the source code](https://github.com/PatricioSva/brain-mri-neural-lab)\n\nThe public demo runs with `streamlit run public_app.py`. It uses three fixed research examples and does not accept uploads. The examples are from the validation split and are not an independent evaluation; see [image attribution](examples/ATTRIBUTION.md).

## Important limitations

This project is for education and research only. It does not detect whether
a tumor is present, is not clinically validated, and must not be used for
medical diagnosis or clinical decisions. There is no "no tumor" class.
Softmax scores are not calibrated clinical probabilities.

## Dataset

The project uses the Figshare Brain Tumor Dataset by Cheng and colleagues:
https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

The local data was obtained from this Hugging Face mirror:
https://huggingface.co/datasets/Srushrey/Figshare_Brain_Tumor

The dataset card lists a CC BY 4.0 license and requires attribution; consult
the source for the terms. The data contains 3,064 slices from 233 patients.
The project uses folds 2–4 for training (1,879 slices), fold 5 for validation
(643), and fold 1 for testing (542). The preparation script checks that
patients do not overlap between splits.

## Model and results

A compact convolutional neural network uses grayscale 64 × 64 images.
An earlier validation report recorded 73.87% accuracy and 73.41% macro F1.
The relationship between that report and the current checkpoint has not been
independently verified.

An earlier test report records 73.62% accuracy and 71.74% macro F1.
The report does not identify its checkpoint by hash, so its exact provenance
has not been independently verified. Results are limited to this dataset.

## Installation

On Linux, create and activate a Python 3.12 virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

For a CPU-only installation, install PyTorch first, then the remaining
dependencies:

    python -m pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt

The CPU package was available for the project's Linux x86-64 environment.
Other platforms may require different PyTorch installation instructions.

## Preparing the data

The dataset is not included in this repository. To download the Parquet
mirror, install the Hugging Face command-line tool and run:

    python -m pip install huggingface_hub
    hf download Srushrey/Figshare_Brain_Tumor --repo-type dataset --local-dir data/raw/mri/figshare_hf

Then prepare the 64 × 64 images and metadata:

    python -m src.prepare_data

This creates files under data/processed/mri. To generate high-resolution
display images for the local validation examples, run:

    python scripts/prepare_display_images.py

The interface displays these images when available, while the model uses the
64 × 64 processed images for predictions. Without the display images, the
interface falls back to the processed images. The full dataset and generated local images
are excluded from Git. Three attributed examples are included for the public demo.

## Running the project

With the project environment activated, run the tests with:

    python -m unittest discover -s tests -v

Start the interface with:

    streamlit run app.py

The checkpoint must be available at models/brain_mri_cnn.pt. Local validation
examples require the processed dataset, which is not included in the repository.

## Reproducibility

The training script sets the PyTorch seed to 42. Two runs on the same CPU
environment produced identical printed logs. The current checkpoint also
matched the weights in a previous local backup. Results may differ across
environments, PyTorch versions, or hardware.

## License

Project code is available under the [MIT License](LICENSE). Research images in `examples/` are separately licensed CC BY 4.0; see [attribution](examples/ATTRIBUTION.md).

## Citation

Cheng J, Huang W, Cao S, et al. (2015). Enhanced Performance of Brain Tumor
Classification via Tumor Region Augmentation and Partition. PLOS ONE 10(10):
e0140381. https://doi.org/10.1371/journal.pone.0140381
