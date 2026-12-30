# Source before downloading weights or running an editor. Set EDIT_DATA first: a folder with about 200 GB free.
: "${EDIT_DATA:?set EDIT_DATA to a folder with about 200 GB free for the model weights}"
export EDIT_DATA EDIT_MODELS=${EDIT_MODELS:-$EDIT_DATA/models/image-edit} EDIT_ENV=${EDIT_ENV:-$EDIT_DATA/envs/mai-final-edit}
export HF_HOME=${HF_HOME:-$EDIT_DATA/cache/huggingface}
export CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export PATH=$EDIT_ENV/bin:$PATH
