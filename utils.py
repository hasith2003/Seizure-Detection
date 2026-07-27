import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def patch_spektral_gcn():
    """
    Spektral GCNConv call function patch.
    Intercepts the mask parameter. If it's a list containing only None values
    (e.g., [None, None]), it converts it to None. This prevents crashes inside
    the Spektral GCNConv library.
    """
    try:
        from spektral.layers import GCNConv
    except ImportError:
        print("[Warning] Spektral library not found. Could not apply GCNConv patch.")
        return

    # Check if already patched
    if getattr(GCNConv, "_is_patched", False):
        return

    old_call = GCNConv.call

    def patched_call(self, inputs, mask=None):
        if isinstance(mask, list) and all(m is None for m in mask):
            mask = None
        return old_call(self, inputs, mask=mask)

    GCNConv.call = patched_call
    GCNConv._is_patched = True
    print("[Info] Successfully patched Spektral GCNConv.call function.")


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """
    Plots a Confusion Matrix and saves the figure if a path is specified.
    """
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Seizure', 'Seizure'])
    
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"[Info] Confusion matrix plot saved to {save_path}")
    plt.show()
