
import csv
import ray
import subprocess
import os
from argparse import ArgumentParser
import sys

# Initialize Ray if it's not already initialized
if not ray.is_initialized():
    ray.init(address='auto')

@ray.remote(num_gpus=1) 
def run_training_job(cli_args):
    try:
        print(f"Starting job with args: {' '.join(cli_args)}")
        project_root = project_root = os.getcwd()
        print("Project Root:",project_root)
        env = os.environ.copy()
        # print(env)
        result = subprocess.run(
            cli_args, 
            check=True, 
            text=True, 
            capture_output=True, 
            cwd=project_root, # Set working directory to project root
            env=env
        )
        # print(f"Job completed successfully. Output:\n{result.stdout}")
        print("\n Job Completed")
        return None
        # return {"status": "success", "output": result.stdout}
    except subprocess.CalledProcessError as e:
        print(f"Job failed with args: {' '.join(cli_args)}. Error:\n{e.stderr}")
        return {"status": "failure", "error": e.stderr}

def main():
    config_file = f'config.csv'
    base_command = [
        "python", "-m", "codes.run_language_modeling",
        "--overwrite_output_dir",
        "--model_name_or_path","gpt2/",
        "--tokenizer_name","gpt2/",
        "--do_train", "--do_eval",
        "--save_steps", "100", "--save_total_limit", "1", "--save_at_last", "yes",
        "--logging_steps", "-1","--seed", "42", "--eval_steps", "1", "--eval_epochs", "1",
        "--max_eval_batches", "100", "--evaluation_strategy", "epoch", "--evaluate_before_training", "yes",
        "--evaluate_during_training", "yes", 
        "--data_folder", "datasets", "--max_seq_len", "1024", "--format_mode", "cat",
        "--per_example_max_grad_norm", "0.1", "--target_delta", "8e-6", 
        "--lr_decay", "no", "--clipping_mode", "ghost",  "--cache_dir", "cache" 
        ]
    jobs = []
    
    
    try:
        with open(config_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Dynamically build the CLI arguments for each row in the CSV
                output_dir = f"runs/{row['peft']}_optimizer_{row['optimizer']}_nonprivate_{row['nonprivate']}_dataset{row['dataset']}_rank{row['rank']}_eps{row['epsilon']}_lr{row['lr']}_eff_BS{int(row['train_bs'])*int(row['grad_acc_steps'])}"
                current_args = base_command + [
                    "--target_epsilon", row['epsilon'],
                    "--learning_rate", row['lr'],
                    "--num_train_epochs", row['epochs'],
                    "--per_device_train_batch_size", row['train_bs'],
                    "--gradient_accumulation_steps", row['grad_acc_steps'],
                    "--per_device_eval_batch_size", row['train_bs'],
                    "--non_private", row['nonprivate'],
                    "--peft", row['peft'],
                    "--output_dir", output_dir,
                    "--logging_dir", output_dir,
                    "--peft_rank",  row['rank'],
                    "--attack_stage", row['attack_stage'],
                    "--pre_num_epochs", row['pre_num_epochs'],
                    "--task_mode", row['dataset'],
                    "--optimizer", row['optimizer'] 
                ]
                # Launch the remote job and store the future object
                jobs.append(run_training_job.remote(current_args))
    except FileNotFoundError:
        print(f"Error: Config file '{config_file}' not found.")
        return

    print(f"Launching {len(jobs)} jobs...")
    
    # Wait for all jobs to complete and get their results
    results = ray.get(jobs)
    
    print("\n--- All jobs finished ---")
    for i, result in enumerate(results):
        print(f"Job {i} result: {result}")


if __name__ == "__main__":
    main()
