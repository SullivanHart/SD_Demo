import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter

# ============ CONFIGURATION ============
# Define the ground truth license plates (set of all valid plates)
GROUND_TRUTH = {
    "OTZ393",  
    "SLT2888"
}

MAX_N = 10  # Maximum list size to test
# ========================================

def normalize_plate(plate):
    """Normalize plate text for comparison (remove spaces, hyphens, uppercase)"""
    if plate is None or plate == '0':
        return None
    return str(plate).upper().replace(' ', '').replace('-', '').replace('.', '')

def calculate_topn_accuracy(results_df, ground_truth, max_n=10):
    """
    Calculate Top-N accuracy for different list sizes.
    Considers a detection correct if it matches ANY plate in ground truth.
    
    Returns:
        accuracies: dict mapping N to accuracy percentage
        detection_analysis: detailed analysis of all detections
    """
    # Normalize ground truth
    ground_truth_norm = {normalize_plate(plate) for plate in ground_truth}
    
    # Collect all unique candidates from all detections
    all_candidates = []
    
    for idx, row in results_df.iterrows():
        # Get candidates from the candidates column
        if 'license_number_candidates' in results_df.columns:
            candidates_str = row.get('license_number_candidates', '')
            if isinstance(candidates_str, str) and candidates_str:
                candidates = candidates_str.split('|')
                for candidate in candidates:
                    normalized = normalize_plate(candidate)
                    if normalized:
                        all_candidates.append(normalized)
        
        # Also add from license_number column
        plate = row.get('license_number', '')
        normalized = normalize_plate(plate)
        if normalized:
            all_candidates.append(normalized)
    
    # Count frequency of each candidate
    candidate_counts = Counter(all_candidates)
    
    # Sort by frequency (most common first)
    sorted_candidates = [plate for plate, count in candidate_counts.most_common()]
    
    print(f"\n[DEBUG] Total unique candidates found: {len(sorted_candidates)}")
    print(f"[DEBUG] Ground truth plates: {ground_truth_norm}")
    print(f"[DEBUG] Top 10 most common candidates: {sorted_candidates[:10]}")
    
    # Find where each ground truth plate appears in the ranked list
    detection_analysis = {}
    for true_plate in ground_truth_norm:
        if true_plate in sorted_candidates:
            position = sorted_candidates.index(true_plate) + 1
            frequency = candidate_counts[true_plate]
            detection_analysis[true_plate] = {
                'found': True,
                'position': position,
                'frequency': frequency
            }
        else:
            detection_analysis[true_plate] = {
                'found': False,
                'position': None,
                'frequency': 0
            }
    
    # Calculate accuracy for each N
    accuracies = {}
    
    for n in range(1, max_n + 1):
        top_n_candidates = set(sorted_candidates[:n])
        
        # Count how many ground truth plates are in top N
        correct = len(ground_truth_norm & top_n_candidates)
        total = len(ground_truth_norm)
        
        accuracies[n] = (correct / total * 100) if total > 0 else 0
        
        # Store which plates are found at this N
        for true_plate in ground_truth_norm:
            if 'top_n_contains' not in detection_analysis[true_plate]:
                detection_analysis[true_plate]['top_n_contains'] = {}
            detection_analysis[true_plate]['top_n_contains'][n] = (true_plate in top_n_candidates)
    
    return accuracies, detection_analysis, sorted_candidates, candidate_counts

def plot_topn_accuracy(accuracies, save_path='topn_accuracy.png'):
    """Create a plot of Top-N accuracy"""
    n_values = sorted(accuracies.keys())
    accuracy_values = [accuracies[n] for n in n_values]
    
    plt.figure(figsize=(10, 6))
    plt.plot(n_values, accuracy_values, marker='o', linewidth=2, markersize=8, color='#2E86AB')
    plt.fill_between(n_values, accuracy_values, alpha=0.3, color='#2E86AB')
    
    plt.xlabel('List Size (N)', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Top-N License Plate Recognition Accuracy', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim(0, 105)
    
    # Add value labels on points
    for n, acc in zip(n_values, accuracy_values):
        plt.annotate(f'{acc:.1f}%', 
                    (n, acc), 
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha='center',
                    fontsize=9,
                    fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] Plot saved to {save_path}")
    plt.close()

def print_detailed_report(accuracies, detection_analysis, sorted_candidates, candidate_counts):
    """Print a detailed text report of the analysis"""
    print("\n" + "="*70)
    print(" TOP-N ACCURACY ANALYSIS REPORT")
    print("="*70)
    
    print("\nACCURACY BY LIST SIZE:")
    print("-" * 70)
    for n in sorted(accuracies.keys()):
        print(f"  Top-{n:2d}: {accuracies[n]:6.2f}%")
    
    print("\n" + "="*70)
    print(" GROUND TRUTH PLATE ANALYSIS")
    print("="*70)
    
    for true_plate, analysis in sorted(detection_analysis.items()):
        print(f"\nPlate: {true_plate}")
        
        if analysis['found']:
            print(f"   ✓ FOUND at position #{analysis['position']}")
            print(f"   Detected {analysis['frequency']} times across all frames")
            
            # Show at which N it becomes correct
            first_correct = None
            for n in sorted(analysis['top_n_contains'].keys()):
                if analysis['top_n_contains'][n]:
                    first_correct = n
                    break
            
            if first_correct:
                print(f"   First appears in: Top-{first_correct}")
        else:
            print(f"   ✗ NOT FOUND in any candidates")
    
    print("\n" + "="*70)
    print(" TOP 15 MOST FREQUENT CANDIDATES")
    print("="*70)
    
    for i, plate in enumerate(sorted_candidates[:15], 1):
        count = candidate_counts[plate]
        is_correct = plate in {normalize_plate(p) for p in GROUND_TRUTH}
        marker = "✓" if is_correct else " "
        print(f"  {marker} #{i:2d}. {plate:10s} (detected {count} times)")
    
    print("\n" + "="*70)

# Main execution
if __name__ == "__main__":
    print("[INFO] Loading test.csv...")
    
    try:
        results = pd.read_csv('test.csv')
        print(f"[INFO] Loaded {len(results)} rows")
    except FileNotFoundError:
        print("[ERROR] test.csv not found! Run main.py first.")
        exit(1)
    
    # Check if ground truth is defined
    if not GROUND_TRUTH:
        print("\n" + "!"*70)
        print(" WARNING: GROUND_TRUTH set is empty!")
        print(" Please edit this script and add the actual license plates.")
        print("!"*70)
        print("\nExample:")
        print("GROUND_TRUTH = {")
        print("    'ABC123',")
        print("    'XYZ789',")
        print("}")
        exit(1)
    
    print(f"[INFO] Ground truth contains {len(GROUND_TRUTH)} plates")
    print(f"[INFO] Analyzing Top-1 through Top-{MAX_N} accuracy...")
    
    # Calculate accuracies
    accuracies, detection_analysis, sorted_candidates, candidate_counts = calculate_topn_accuracy(
        results, GROUND_TRUTH, MAX_N
    )
    
    # Generate plot
    plot_topn_accuracy(accuracies, 'topn_accuracy.png')
    
    # Print detailed report
    print_detailed_report(accuracies, detection_analysis, sorted_candidates, candidate_counts)
    
    # Save summary to CSV
    summary_df = pd.DataFrame([
        {'N': n, 'Accuracy_Percent': acc}
        for n, acc in sorted(accuracies.items())
    ])
    summary_df.to_csv('topn_accuracy_summary.csv', index=False)
    print(f"\n[INFO] Summary saved to topn_accuracy_summary.csv")
    
    # Save detailed candidate list
    candidates_df = pd.DataFrame([
        {
            'Rank': i + 1,
            'Plate': plate,
            'Frequency': candidate_counts[plate],
            'Is_Correct': plate in {normalize_plate(p) for p in GROUND_TRUTH}
        }
        for i, plate in enumerate(sorted_candidates)
    ])
    candidates_df.to_csv('all_candidates_ranked.csv', index=False)
    print(f"[INFO] All candidates saved to all_candidates_ranked.csv")