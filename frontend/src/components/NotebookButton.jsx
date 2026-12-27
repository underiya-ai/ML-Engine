import { useMutation } from "@tanstack/react-query";

// "Download for notebook": a ZIP with the model, its code, requirements and an example notebook
// that runs in Jupyter, Google Colab, Kaggle or a plain Python script.
export default function NotebookButton({ download, label = "Notebook ZIP" }) {
  const mutation = useMutation({ mutationFn: download });
  if (mutation.isPending) return <span className="text-ink-3">Preparing ZIP…</span>;
  return (
    <span className="inline-flex items-center gap-2">
      <button
        className="link"
        onClick={() => mutation.mutate()}
        title="ZIP with the model, its code, requirements.txt and an example notebook: runs in Jupyter, Colab or Kaggle"
      >
        {label}
      </button>
      {mutation.isError && <span className="text-xs text-berry">{mutation.error?.message || "Download failed"}</span>}
    </span>
  );
}
