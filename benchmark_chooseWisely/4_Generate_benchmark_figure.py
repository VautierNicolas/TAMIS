import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

test_methods = ["TAMIS"]

plt.rcParams['xtick.major.pad']='0'

# Set up methods' colors
methods_colors = {
    "oracle": "#FFFFFF",
    "avg_ens": "#FF7133",
    "best_ms": "#33D4FF",
    "detectors": "#CCCCCC",
    "feature_based": "#91AAC2",
    "sit": "#FFB522",
    "conv": "#4494FF",
    "conv_2": "#0048FF",
    "rocket": "#EA7DFF",
    "best_ad_train": "#228B22",
    "worst_ad_test": "#8B0000",
}

# Replace this value with "AUC_PR" or "VUS_PR" to obtain the corresponding results
measure_name = 'VUS_PR'

# Uncomment this command and all plt.savefig(...) commands to save the generated figures
# figure_path = 'dummy/path/{}.svg'

df = pd.read_csv('all_accuracy_{}.csv'.format(measure_name))
if 'Unnamed: 0' in df.columns:
    df = df.drop(labels='Unnamed: 0', axis=1)

methods_conv = [
    'inception_time_{}',
    'convnet_{}',
    'resnet_{}',]

methods_sit = [
    'sit_conv_{}',
    'sit_linear_{}',
    'sit_stem_{}',
    'sit_stem_relu_{}',]

methods_ts = ['rocket_{}']

methods_feature = [
    'ada_boost_{}',
    'knn_{}',
    'decision_tree_{}',
    'random_forest_{}',
    'mlp_{}',
    'bayes_{}',
    'qda_{}',
    'svc_linear_{}']

old_methods = ['IFOREST', 'LOF', 'MP', 'NORMA', 'IFOREST1', 'HBOS', 'OCSVM','PCA', 'AE', 'CNN', 'LSTM', 'POLY']

Base_methods = ['Avg Ens','Oracle']

all_length = [16, 32, 64, 128, 256, 512, 768, 1024]

all_methods_ens = [meth.format(length) for meth in methods_conv for length in all_length]
all_methods_ens += [meth.format(length) for meth in methods_sit for length in all_length]
all_methods_ens += [meth.format(length) for meth in methods_ts for length in all_length]
all_methods_ens += [meth.format(length) for meth in methods_feature for length in all_length]

# Keep only the methods that exist in the results you read
all_methods = old_methods + Base_methods + all_methods_ens
all_methods = [x for x in all_methods if x in df.columns]

# Create a list of all different classes of methods
split = [x.rsplit('_', 1)[0] for x in all_methods]
used = set()
all_methods_class = [x for x in split if x not in used and (used.add(x) or True)]

all_length = [16, 32, 64, 128, 256, 512, 768, 1024]

template_names = {
    'inception_time_{}': 'InceptTime-{}',
    'convnet_{}': 'ConvNet-{}',
    'resnet_{}': 'ResNet-{}',
    'sit_conv_{}': 'SiT-conv-{}',
    'sit_linear_{}': 'SiT-linear-{}',
    'sit_stem_{}': 'SiT-stem-{}',
    'sit_stem_relu_{}': 'SiT-stem-ReLU-{}',
    'rocket_{}': 'Rocket-{}',
    'ada_boost_{}': 'AdaBoost-{}',
    'knn_{}': 'kNN-{}',
    'decision_tree_{}': 'DecisionTree-{}',
    'random_forest_{}': 'RandomForest-{}',
    'mlp_{}': 'MLP-{}',
    'bayes_{}': 'Bayes-{}',
    'qda_{}': 'QDA-{}',
    'svc_linear_{}': 'SVC-{}',
    'IFOREST': 'IForest',
    'LOF': 'LOF',
    'MP': 'MP',
    'NORMA': 'NormA',
    'IFOREST1': 'IForest1',
    'HBOS': 'HBOS',
    'OCSVM': 'OCSVM',
    'PCA': 'PCA',
    'AE': 'AE',
    'CNN': 'CNN',
    'LSTM': 'LSTM',
    'POLY': 'POLY',
    'Avg Ens': 'Avg Ens',
    'Oracle': 'Oracle',
    'VUS_PR': 'VUS-PR',
    'label': 'Label',
    'best_ms': 'Best MS',
    'convnet': 'ConvNet',
    'resnet': 'ResNet',
    'rocket': 'Rocket',
    'knn': 'kNN',
    'sit_stem': 'SiT-stem',
    'sit': 'SiT',
    'feature_based': 'Feature-based',
    'AUC_PR': 'AUC-PR',
    'best_old': 'Best detector'
}
for detector in test_methods:
    template_names[detector] = detector

final_names = {}
for length in all_length:
    for key, value in template_names.items():
        if '{}' in key:
            new_key = key.format(length)
            new_value = value.format(length)
            final_names[new_key] = new_value
        else:
            final_names[key] = value


def plot_result_boxplot_dataset():
    plt.rcParams.update({'font.size': 18})
    plt.figure(figsize=(10, 5))
    plt.grid(color='k', linestyle='--', linewidth=1, alpha=0.2)

    # Calculate the mean performance for each Model Selector (MS)
    method_means = df[[x for x in all_methods_ens if x in df.columns]].mean()
    best_ms = method_means.idxmax()  # Best MS may differ since results are may slightly vary (although distributions are solid)
    #     best_ms = 'resnet_1024' # Best model selector at the time publishing of our paper
    print(f"Best Model Selector (MS) is: {final_names[best_ms]}")

    old_method_order = ['OCSVM', 'POLY', 'LSTM', 'CNN', 'HBOS', 'PCA', 'IFOREST', 'AE', 'LOF', 'IFOREST1', 'MP',
                        'NORMA']
    old_method_means = df[[x for x in old_method_order if x in df.columns]].mean()
    best_old = old_method_means.idxmax()  # Best MS may differ since results are may slightly vary

    my_pal = {best_old: methods_colors["detectors"]}
    my_test = {detector: methods_colors["best_ms"] for detector in test_methods}
    my_pal = {**my_pal, **{"Avg Ens": methods_colors["detectors"], best_ms: methods_colors["detectors"]}, **my_test,
              **{'Oracle': methods_colors["oracle"]}}

    tmp_methods = [best_old] + ['Avg Ens', best_ms] + test_methods + ['Oracle']
    bplot = sns.boxplot(data=df[tmp_methods], palette=my_pal, showfliers=False, saturation=1, whis=0.241289844)

    xticks_labels = []
    for x in tmp_methods:
        if x == best_ms:
            xticks_labels.append(final_names['best_ms'])
        elif x == best_old:
            xticks_labels.append(final_names['best_old'])
        elif x != best_ms:
            xticks_labels.append(final_names[x])

    plt.xticks(list(range(len(xticks_labels))), xticks_labels, rotation=45)
    plt.ylabel(final_names[measure_name])

    plt.axvline(0.5, color='black', linestyle='--')
    plt.tight_layout()
    #     plt.savefig(figure_path.format('1_intro_fig_1'), transparent=True)

    plt.savefig("figure.pdf", format="pdf")
    plt.savefig("figure.svg", format="svg")

    plt.show()
    plt.close()


plot_result_boxplot_dataset()