# PyTorch Fundamentals

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/banner-dark.svg">
    <img src="images/banner-light.svg" width="100%" alt="Generative AI: PyTorch fundamentals, diffusion and paper notebooks">
  </picture>
</p>

<p align="center">
  <a href="https://aisuko.github.io/generative-ai/"><img src="https://img.shields.io/badge/site-GitHub_Pages-BE1870?style=flat-square" alt="site"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/framework-PyTorch-0B1D3A?style=flat-square" alt="framework"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-see_LICENSE-46587A?style=flat-square" alt="license"></a>
</p>

<p align="center">
  <a href="#notebooks">Notebooks</a> · <a href="#on-macos">macOS</a> · <a href="#contributing">Contributing</a> · <a href="https://github.com/Aisuko/notebooks">More notebooks</a>
</p>

---

Learn the fundamentals of deep learning with PyTorch. This beginner-friendly path introduces the key concepts of building machine learning models across speech, vision and natural language processing.

**Before you start:** basic Python, Jupyter Notebooks and a basic understanding of machine learning.

For more, see [ML tasks on Kaggle with GPUs](https://github.com/Aisuko/notebooks).

> [!NOTE]
> Some notebooks have bugs caused by differing dependency versions. Please open an issue to discuss them.

<!-- NOTEBOOKS:START -->
## Notebooks

_Auto-generated from `.ipynb` files. Run `python3 scripts/generate_readme_notebooks.py` to update._

<details>
<summary><b>Causality</b> · 1 notebook</summary>

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[Demo for causal head gating](causality/demo-for-causal-head-gating.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/causality/demo-for-causal-head-gating.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/causality/demo-for-causal-head-gating.ipynb)|

</details>

<details>
<summary><b>Diffusion</b> · 12 notebooks</summary>

#### Diffusers

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[Basic training model](diffusion/diffusers/basic_training_model.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/basic_training_model.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/basic_training_model.ipynb)|
|2|[Deconstruct basic pipeline](diffusion/diffusers/deconstruct_basic_pipeline.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/deconstruct_basic_pipeline.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/deconstruct_basic_pipeline.ipynb)|
|3|[Deconstruct the stable diffusion pipline](diffusion/diffusers/deconstruct_the_stable_diffusion_pipline.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/deconstruct_the_stable_diffusion_pipline.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/deconstruct_the_stable_diffusion_pipline.ipynb)|
|4|[Details for models scheduler](diffusion/diffusers/details_for_models_scheduler.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/details_for_models_scheduler.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/details_for_models_scheduler.ipynb)|
|5|[Effective and efficient diffusion](diffusion/diffusers/effective_and_efficient_diffusion.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/effective_and_efficient_diffusion.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/effective_and_efficient_diffusion.ipynb)|
|6|[Generating by fp16](diffusion/diffusers/generating_by_fp16.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/generating_by_fp16.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/generating_by_fp16.ipynb)|
|7|[Load checkpoints models schedulers](diffusion/diffusers/load_checkpoints_models_schedulers.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/load_checkpoints_models_schedulers.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/load_checkpoints_models_schedulers.ipynb)|
|8|[Loading different sd formats](diffusion/diffusers/loading_different_sd_formats.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/loading_different_sd_formats.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/loading_different_sd_formats.ipynb)|
|9|[Schedulers performance](diffusion/diffusers/schedulers_performance.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/schedulers_performance.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/schedulers_performance.ipynb)|
|10|[Stable diffusion v1 5 demo](diffusion/diffusers/stable_diffusion_v1_5_demo.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/stable_diffusion_v1_5_demo.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/stable_diffusion_v1_5_demo.ipynb)|
|11|[Stable diffusion with diffusers](diffusion/diffusers/stable_diffusion_with_diffusers.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/stable_diffusion_with_diffusers.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/stable_diffusion_with_diffusers.ipynb)|
|12|[Using safetensors](diffusion/diffusers/using_safetensors.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/diffusion/diffusers/using_safetensors.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/diffusion/diffusers/using_safetensors.ipynb)|

</details>

<details>
<summary><b>Paper implementation</b> · 2 notebooks</summary>

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[Qlora for ft falcon 7b](implementation/qlora_for_ft_falcon_7b.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/implementation/qlora_for_ft_falcon_7b.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/implementation/qlora_for_ft_falcon_7b.ipynb)|
|2|[The annotated diffusion model](implementation/the_annotated_diffusion_model.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/implementation/the_annotated_diffusion_model.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/implementation/the_annotated_diffusion_model.ipynb)|

</details>

<details>
<summary><b>Introduce to PyTorch</b> · 19 notebooks</summary>

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[About the optimization loop](pytorch/about_the_optimization_loop.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/about_the_optimization_loop.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/about_the_optimization_loop.ipynb)|
|2|[Automatic differentiation](pytorch/automatic_differentiation.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/automatic_differentiation.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/automatic_differentiation.ipynb)|
|3|[Building the model layer](pytorch/building_the_model_layer.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/building_the_model_layer.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/building_the_model_layer.ipynb)|
|4|[Load and run model predictions](pytorch/load_and_run_model_predictions.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/load_and_run_model_predictions.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/load_and_run_model_predictions.ipynb)|
|5|[Loading and normalizing datasets](pytorch/loading_and_normalizing_datasets.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/loading_and_normalizing_datasets.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/loading_and_normalizing_datasets.ipynb)|
|6|[The full model building process](pytorch/the_full_model_building_process.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/the_full_model_building_process.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/the_full_model_building_process.ipynb)|
|7|[What are tensors](pytorch/what_are_tensors.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/what_are_tensors.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/what_are_tensors.ipynb)|

#### Audio classification with PyTorch

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[Audio transforms and visualizations](pytorch/audio_classification/audio_transforms_and_visualizations.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/audio_classification/audio_transforms_and_visualizations.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/audio_classification/audio_transforms_and_visualizations.ipynb)|
|2|[Understand audio data and concepts](pytorch/audio_classification/understand_audio_data_and_concepts.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/audio_classification/understand_audio_data_and_concepts.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/audio_classification/understand_audio_data_and_concepts.ipynb)|

#### Computer vision with PyTorch

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[Introduction to cv with pytorch](pytorch/computer_vision/introduction_to_cv_with_pytorch.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/computer_vision/introduction_to_cv_with_pytorch.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/computer_vision/introduction_to_cv_with_pytorch.ipynb)|
|2|[Lightweight networks and mobileNet](pytorch/computer_vision/lightweight_networks_and_mobileNet.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/computer_vision/lightweight_networks_and_mobileNet.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/computer_vision/lightweight_networks_and_mobileNet.ipynb)|
|3|[Pre trained models and transfer learning](pytorch/computer_vision/pre_trained_models_and_transfer_learning.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/computer_vision/pre_trained_models_and_transfer_learning.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/computer_vision/pre_trained_models_and_transfer_learning.ipynb)|
|4|[Training a simple dense neural network](pytorch/computer_vision/training_a_simple_dense_neural_network.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/computer_vision/training_a_simple_dense_neural_network.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/computer_vision/training_a_simple_dense_neural_network.ipynb)|
|5|[Training multi layer convolutional neural network](pytorch/computer_vision/training_multi_layer_convolutional_neural_network.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/computer_vision/training_multi_layer_convolutional_neural_network.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/computer_vision/training_multi_layer_convolutional_neural_network.ipynb)|
|6|[Use a convolutional neural network](pytorch/computer_vision/use_a_convolutional_neural_network.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/computer_vision/use_a_convolutional_neural_network.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/computer_vision/use_a_convolutional_neural_network.ipynb)|

#### Natural language processing with PyTorch

|No|Title|Open in Kaggle|Open in Colab|
|---|---|---|---|
|1|[Capture patterns with recurrent neural networks](pytorch/natural_language_processing/capture_patterns_with_recurrent_neural_networks.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/capture_patterns_with_recurrent_neural_networks.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/capture_patterns_with_recurrent_neural_networks.ipynb)|
|2|[Generate text with recurrent networks](pytorch/natural_language_processing/generate_text_with_recurrent_networks.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/generate_text_with_recurrent_networks.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/generate_text_with_recurrent_networks.ipynb)|
|3|[Represent words with embeddings](pytorch/natural_language_processing/represent_words_with_embeddings.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/represent_words_with_embeddings.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/represent_words_with_embeddings.ipynb)|
|4|[Representing text as tensors](pytorch/natural_language_processing/representing_text_as_tensors.ipynb)|[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/representing_text_as_tensors.ipynb)|[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aisuko/generative-ai/blob/main/pytorch/natural_language_processing/representing_text_as_tensors.ipynb)|

</details>
<!-- NOTEBOOKS:END -->

## On macOS

All notebooks support [MPS](https://aisuko.gitbook.io/wiki/ai-techniques/large-language-model/metal), except those that use fp16 speed-up ([the kernel crashes](https://github.com/microsoft/vscode-jupyter/issues/13828)).

<details>
<summary><b>Screenshot: MPS in use</b></summary>

![mps](images/image.png)

</details>

## Contributing

Contributions are welcome. Please follow the [contributing guidelines](CONTRIBUTING.md).

## Acknowledgements

- [Hugging Face diffusers](https://github.com/huggingface/diffusers)
- [Microsoft Learn](https://learn.microsoft.com/en-au/training/modules/intro-machine-learning-pytorch/)
