#!/bin/bash

experiments=$(jq -r 'keys[]' "data/checkpoints/best_models.json")
backbones=$(jq -r 'to_entries[0].value | keys[]' "data/checkpoints/best_models.json")

eval_types=("$@")
if [ ${#eval_types[@]} -eq 0 ]; then
    eval_types=("levelso1o" "thingso1o" "rewardlearning" "categorylearning" "icl")
fi

for eval_type in "${eval_types[@]}"; do
    if [ "$eval_type" = "brainrsa" ]; then
        # one job per dataset x backbone x ncsnr threshold; LAION-fMRI runs through bin/laion_rsa.slurm
        SETUPS=${BRAINRSA_SETUPS:-"base,tefull,main,dinosae,pca,whiten,randproj"}
        for dataset in things; do
            for backbone in $backbones; do
                for th in 0.1005 0.1429 0.2294; do
                    job_name="brainrsa_${dataset}_${backbone}_th${th}"
                    sbatch --job-name="$job_name" bin/eval.slurm "$eval_type" "$dataset" "$backbone" "$th" "max" "$SETUPS"
                done
            done
        done
        continue
    fi
    if [ "$eval_type" = "icl" ]; then
        # ICL eval only uses main model for each backbone
        for backbone in $backbones; do
            job_name="icl_main_${backbone}"
            sbatch --job-name="$job_name" bin/eval.slurm "$eval_type" "main" "$backbone"
        done
        continue
    fi
    for experiment in $experiments; do
        experiment=$(echo "$experiment" | tr -d "[]")
        for backbone in $backbones; do
            job_name="${eval_type}_${experiment}_${backbone}"
            sbatch --job-name="$job_name" bin/eval.slurm "$eval_type" "$experiment" "$backbone"
        done
    done
done
