#!/bin/bash
# Parent of Origin Prediction using Pooch

# Reduce known pandas warning noise from external pofo_tools utilities.
warning_filters="ignore:The default of observed=False is deprecated and will be changed to True in a future version of pandas:FutureWarning,ignore:DataFrame is highly fragmented:Warning"
if [ -n "${PYTHONWARNINGS:-}" ]; then
	export PYTHONWARNINGS="${PYTHONWARNINGS},${warning_filters}"
else
	export PYTHONWARNINGS="$warning_filters"
fi

pooch_tool_dir=$(realpath "$1")
# pooch_tool_dir points at the pofo_tools package dir; its parent (src/) must be
# on PYTHONPATH so "from pofo_tools.utils import *" resolves when running the
# scripts directly instead of via an installed package.
export PYTHONPATH="$(dirname "$pooch_tool_dir")${PYTHONPATH:+:$PYTHONPATH}"
mainDir=$(realpath "$2")
model_pattern=$3
mapfile -t model_glob < <(compgen -G "$model_pattern")
if [[ ${#model_glob[@]} -ne 1 ]]; then
	echo "Error: expected exactly one model for pattern '$model_pattern', found ${#model_glob[@]}." >&2
	exit 1
fi
model=$(realpath "${model_glob[0]}")
sample=$4
REF_NAME=$5
chr=$6
# Snakefile passes hap1_bed, hap2_bed, then the sex mapping file, in that order
hap1_met=$7
hap2_met=$8
mapFile=$9
fofn=${10:-"$mainDir/prediction/$sample.fofn"}

mkdir -p "$mainDir/prediction"
sex=$(grep -w "$sample" "$mapFile" | awk '{print $2}')

if [ "$sex" == "Male" ] && [ "$chr" == "chrX" ]; then
	echo "$sample is Male, skipping chromosome X for parent of origin prediction."
	touch "$mainDir/prediction/$chr.predict.out"
	exit 0
fi

if [ "$sex" == "Female" ] && [ "$chr" == "chrX" ]; then
	echo -e "$sample is Female and chromosome is $chr"
	echo -e "Calculate XIST activity" 
	this_script="$(realpath "$(dirname "$0")")"
	xist_bed=$this_script/../../resources/xist_promoter.bed
	xist_proportion() (
		set -o pipefail
		gzip -cdf -- "$1" | bedtools intersect -a "$xist_bed" -b - -wa -wb | awk '
			NF == 7 { proportion += $7; loci++ }
			NF == 8 { coverage += $7; methylated += $8 }
			END {
				if (coverage > 0) print methylated / coverage
				else if (loci > 0) print proportion / loci
				else print 0
			}'
	)
	if ! hap1_xist_methylation_proportion=$(xist_proportion "$hap1_met") ||
	   ! hap2_xist_methylation_proportion=$(xist_proportion "$hap2_met"); then
		echo "Warning: could not read XIST promoter methylation." >&2
		exit 1
	fi

	diff=$(awk -v h1="$hap1_xist_methylation_proportion" -v h2="$hap2_xist_methylation_proportion" 'BEGIN {print h1 - h2}')
	printf 'Sample\tXIST_diff\n%s\t%s\n' "$sample" "$diff" > "$mainDir/prediction/xist_level.tsv"
	predict_script="$pooch_tool_dir/predict_XIST_adjust.py"
	predict_args=(--xist "$mainDir/prediction/xist_level.tsv")
	createMethylDataset_script="$pooch_tool_dir/createMethylDataset_xist.py"
else
	predict_script="$pooch_tool_dir/predict.py"
	predict_args=()
	createMethylDataset_script="$pooch_tool_dir/createMethylDataset.py"
fi


if [ ! -s "$fofn" ]; then
# echo -e "$fofn is not -not empty or does not exist. Please check the file path and ensure it is correct." 
# exit 1
echo "$fofn is empty, so generating one"
touch "$fofn"
echo -e "$sample\tHap1\t$hap1_met" >> "$fofn"
echo -e "$sample\tHap2\t$hap2_met" >> "$fofn"
fi

# for bed_file in $(cut -f 3 $fofn ); do
#    sed -i '/^chr/!s/^/chr/' $bed_file
# done
echo "Creating methylation dataset for $sample on chromosome $chr"
## Step1 : Run Pooch : createMethylDataset
python "$createMethylDataset_script" \
	--chr "$chr" \
	--input-fofn "$fofn" \
	--output-file "$mainDir/prediction/$chr.createMethylDataset.out" \
	--log-file "$mainDir/prediction/$chr.createMethylDataset.log" \
	--sex-mapping-file "$mapFile" \
	--filter-model "$model"

## Step2 : Run Pooch : createDiffDatasetFromMethylDataset
if [[ -f "$mainDir/prediction/$chr.createMethylDataset.out" ]]; then
echo "Creating differential methylation dataset for $sample on chromosome $chr"
python "$pooch_tool_dir/createDiffDatasetFromMethylDataset.py" \
	--input-methyl-dataset "$mainDir/prediction/$chr.createMethylDataset.out" \
	-L Hap1 -R Hap2 \
	-c "$chr" \
	-l "$mainDir/prediction/$chr.createDiffDatasetFromMethylDataset.log" \
	--output-file "$mainDir/prediction/$chr.createDiffDatasetFromMethylDataset.out"
else
	echo "Error: $mainDir/prediction/$chr.createMethylDataset.out not found. Differential methylation dataset creation failed for $sample on chromosome $chr."
	exit 1
fi	

## Step3 : Run Pooch : predict
if [[ -f "$mainDir/prediction/$chr.createDiffDatasetFromMethylDataset.out" ]]; then
echo "Predicting parent of origin for $sample on chromosome $chr"
python "$predict_script" \
	-i "$mainDir/prediction/$chr.createDiffDatasetFromMethylDataset.out" \
	-M "$model" \
	-o "$mainDir/prediction/$chr.predict.out" \
	-l "$mainDir/prediction/$chr.predict.log" \
	"${predict_args[@]}"
else 
	echo "Error: $mainDir/prediction/$chr.createDiffDatasetFromMethylDataset.out not found. Prediction failed for $sample on chromosome $chr."
	exit 1
fi
