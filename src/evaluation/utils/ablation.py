
from evaluation_main import TEST_MODELS, TOKEN_LIMITS, TEST_DATASETS, SAMPLES_PER_DATASET, OUTPUT_DIR

def run_token_ablation(start_id: int = 0, end_id: int = None):

    """Run complete token limit ablation"""
    
    print(f"\n{'#'*80}")
    print(f"# TOKEN LIMIT ABLATION STUDY")
    print(f"# Models: {len(TEST_MODELS)}")
    print(f"# Token limits: {TOKEN_LIMITS}")
    print(f"# Datasets: {len(TEST_DATASETS)}")
    print(f"{'#'*80}\n")
    
    all_results = []
    
    # For each dataset
    for dataset_name, (loader_func, task_type) in TEST_DATASETS.items():
        
        print(f"\n{'='*80}")
        print(f"DATASET: {dataset_name.upper()}")
        print(f"{'='*80}\n")
        
        # Load samples
        load_up_to = end_id if end_id is not None else SAMPLES_PER_DATASET
        samples, _ = loader_func(num_samples=load_up_to)
        end = end_id if end_id is not None else len(samples)
        samples = samples[start_id:end]
        print(f"📌 Processing samples {start_id} to {end} ({len(samples)} total)")
        # For each token limit
        for token_limit in TOKEN_LIMITS:
            
            print(f"\n📏 Testing token limit: {token_limit}")
            
            # ✅ KEY: Add token_limit to each sample
            for sample in samples:
                sample['token_limit'] = token_limit
            
            # Create prober
            prober = CrossModelProber(
                model_names=TEST_MODELS,
                output_dir=str(OUTPUT_DIR / f"{dataset_name}_{token_limit}"),
                debug=False
            )
            
            # Probe all samples
            # Probe all samples
            # ✅ AFTER
            output_file = OUTPUT_DIR / f"{dataset_name}_{token_limit}_results.csv"  # moved up
            buffer = []

            for i, sample in enumerate(tqdm(samples, desc=f"  {dataset_name} @ {token_limit} tokens")):
                try:
                    sample_responses = prober.probe_sample(sample, task_type)
                    buffer.extend(sample_responses)
                except Exception as e:
                    print(f"❌ Error: {e}")
                    continue

                # ✅ Incremental save every 10 samples — survives any kill
                if (i + 1) % 1 == 0 and buffer:
                    df = pd.DataFrame([asdict(r) for r in buffer])
                    df.to_csv(output_file, mode="a",
                            header=not output_file.exists(), index=False)
                    buffer = []

            # Save any remaining responses after the loop
            if buffer:
                df = pd.DataFrame([asdict(r) for r in buffer])
                df.to_csv(output_file, mode="a",
                        header=not output_file.exists(), index=False)

            # Read back the full file for summary stats
            if not output_file.exists():
                print(f"⚠️ No responses collected for {dataset_name} @ {token_limit}")
                continue

            df = pd.read_csv(output_file)
            
            # Calculate summary
            for model in df['model_name'].unique():
                model_df = df[df['model_name'] == model]
                accuracy = model_df['is_correct'].mean()
                avg_tokens = model_df['output_tokens'].mean()
                hit_limit = (model_df['output_tokens'] >= (token_limit - 10)).mean()
                
                result = {
                    'dataset': dataset_name,
                    'model': model,
                    'token_limit': token_limit,
                    'accuracy': accuracy,
                    'avg_output_tokens': avg_tokens,
                    'hit_limit_pct': hit_limit * 100,
                    'n_samples': len(model_df)
                }
                all_results.append(result)
            
            print(f"  ✅ Saved: {output_file}")
            
            # Cleanup
            prober.cleanup_all_models()
    
    # Save aggregate results
    if not all_results:
        print("⚠️ No results to summarize — all slices were empty or errored.")
        return
    
    results_df = pd.DataFrame(all_results)
    aggregate_file = OUTPUT_DIR / "aggregate_results.csv"
    results_df.to_csv(aggregate_file, index=False)
    
    print(f"\n{'#'*80}")
    print(f"# ABLATION COMPLETE")
    print(f"{'#'*80}")
    print(f"\n📁 Results saved to: {OUTPUT_DIR}")
    
    # Print summary
    print_summary(results_df)


def print_summary(df):
    """Print summary table"""
    
    print(f"\n{'='*80}")
    print(f"📊 SUMMARY: Accuracy by Token Limit")
    print(f"{'='*80}\n")
    
    for dataset in df['dataset'].unique():
        print(f"\n{dataset.upper()}:")
        dataset_df = df[df['dataset'] == dataset]
        
        for model in dataset_df['model'].unique():
            model_short = model.split('/')[-1]
            print(f"\n  {model_short}:")
            
            model_df = dataset_df[dataset_df['model'] == model].sort_values('token_limit')
            
            for _, row in model_df.iterrows():
                print(f"    {row['token_limit']:4d} tokens: {row['accuracy']*100:5.1f}% "
                      f"(avg tokens: {row['avg_output_tokens']:.0f}, "
                      f"hit limit: {row['hit_limit_pct']:.0f}%)")
