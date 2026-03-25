# TTLoRA-DP
A differentially private training framework for TTLoRA extending ghost clipping from private-transformer.

## Download Repo
Download the TTLoRA-DP repo and navigate to the directory as the working directory. This might take few minutes as it contains GPT2 model too.  

## Create Virtual Environment
The initial ghost clipping pipeline was created using `python=3.8.0`, we extended the code base to perform the experiments and use the same version.

`conda create --name ttloradp python=3.8.0` this creates a virtual environment as ttloradp.

`conda activate ttloradp` this activates the ttloradp environment.

## Install requirements in the environment
`pip install -r requirements.txt`

If it misses any package installment, pip install manually and make sure the versions are followed as per the requirement.txt file.

If you face error like this: `ImportError: cannot import name 'is_torch_tpu_available' from 'transformers.file_utils'`, we recommend to check the transformer version (which might get updated while installing other packages) and install the required version which is `transformers==4.20.1`

## Ray server
We used single node 4 GPUs based HPC settings. As the codebase doesn't support distributed training, we use ray remote service to utilize all 4 GPUs at once which runs multiple experiments in the single node. So, we recommend to use ray service to run the experiments. 

Start ray service `ray start --head` and run `ray status` to see if ray has successfully started. 

## Run code
Once the ray is started, you can run the experiments. The runs are dependent on the `config.csv` file which acts as the configuration setting for the runs. The details about the configuration settings are explained in the next section. Please refer that to set the variable as per your requirement. Once the config file is set, you can now run the experiment. 

`python run_remote_language_modeling.py`

Once, the experiments start running, you can check the output logs in `stdout_log.txt` found inside the directories under `runs` directory (it appears once you start the runs).


## Configure the settings
You can find config.csv file in the folder. This defines the configuration you want to train the model with. The options and how they change the configurations are listed below:

`peft` - This specifies what type of adaptation to train; `[options]: fft, ttlora, lora` <br>

`dataset` - This specifies what type of data to train on; `[options]: enron, ptb` <br>

`rank` - This specifies the rank of the adaptation; fft doesn't need any rank so keeping any number won't affect the training; `[options]: integer number (we experimented using 2-16 ranks)` <br>

`nonprivate` - This specifies if the training is run as private or nonprivate; `[options]: yes, no` <br>

`epsilon` - This specifies the budget of DP training; When nonprivate is yes then this value doesn't affect the training; `[options]: any floating number (we experimented using 0.5, 3.0, 5.0, 8.0)` <br>

`lr` - This specifies the learning rate of the model which differs based on the adaptation; we recommend the best learning rate as `fft: 1e-4, lora: 5e-4, ttlora:5e-3`<br>

`train_bs` - This specifies the per device training batch size which is same for evaluation as well, this should be set based on which GPU you are using; we recommend `8 batch size for 40GB GPU and 16 for 80GB GPU`<br>

`grad_acc_steps` - This specifies the factor to determine the effective batch size; we experimented with 32 effective batch size keeping this variable as `4 for 40GB GPU and 2 for 80GB GPU`<br>

`epochs` - This specifies the number of epochs of the training; `[options]: any integer`<br>

`attack_stage` - This specifies if the attack protocol is to be activated on not; `[options]: warmup, None`<br>

`pre_num_epochs` - If the attack_stage set to warmup then it defines the number of warmup epochs else when None, the value doesn't affect the training; `[options]: any integer`<br>

### Experiment 1: DP-Training Without Attack Protocol
An example of configuration in this setting looks like this: 
`peft,dataset,rank,nonprivate,epsilon,lr,train_bs,grad_acc_steps,epochs,attack_stage,pre_num_epochs`<br>
`fft,enron,0,no,0.5,1e-4,8,4,15,None,0`<br>
`lora,enron,2,no,0.5,5e-4,8,4,15,None,0`<br>
`ttlora,enron,2,no,0.5,5e-3,8,4,15,None,0`<br>

### Experiment 2: DP-Training With Attack Protocol
An example of configuration in this setting looks like this: 
`peft,dataset,rank,nonprivate,epsilon,lr,train_bs,grad_acc_steps,epochs,attack_stage,pre_num_epochs`<br>
`fft,enron,0,no,0.5,1e-4,8,4,15,Warmup,2`<br>
`lora,enron,2,no,0.5,5e-4,8,4,15,Warmup,2`<br>
`ttlora,enron,2,no,0.5,5e-3,8,4,15,Warmup,2`<br>

### Experiment 3: Non Private Training With Attack Protocol
An example of configuration in this setting looks like this: 
`peft,dataset,rank,nonprivate,epsilon,lr,train_bs,grad_acc_steps,epochs,attack_stage,pre_num_epochs`<br>
`fft,enron,0,yes,0,1e-4,8,4,200,Warmup,5`<br>
`lora,enron,2,yes,0,5e-4,8,4,200,Warmup,5`<br>
`ttlora,enron,2,yes,0,5e-3,8,4,200,Warmup,5`<br>

We use 200 epochs in this as we have implemented early stopping mechanism in non private training setting. Once the checkpoint is stable, we use the privacy metrics of that checkpoint to establish a stable attack in the converged model. In case of DP training, we cannot setup early stopping mechanism as the noise multiplier calculation depends upon the number of training steps which needs to be defined before the training starts. 

### Metrics to Watch
Every run creates it own folder inside runs directory. Inside those folder, you can find the metrics to watch. 

#### Private Training without Attack Protocol
In this setting, you can find `log_history.json` which logs train perplexity and eval perplexity along with epsilon spent, noise used, snr etc. 

#### Private Training with Attack Protocol
In this setting, you can find `log_history.json`, `priv_metric.json` and `warmup.json`. The `priv_metric.json` tells you about the privacy measures of the run containing, roc_auc and ref_roc_auc (we use this to report MIA AUC) along with different TPRs at FPRs and validation perplexity as well. The `warmup.json` logs validation perplexity changes during the warmup phase along with generalization gap and losses during the training. 

#### Non Private Training with Attack Protocol
In this setting, you can find, `log_history.json`, `priv_metric.json` and `warmup.json` logs. 

