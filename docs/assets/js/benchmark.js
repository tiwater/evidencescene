const search = document.querySelector("#bench-search");
const experiments = Array.from(document.querySelectorAll("#experiment-list li"));
document.querySelector("#bench-search-label").hidden = false;
search.addEventListener("input", () => {
  const terms = search.value.toLowerCase().trim().split(/\s+/);
  let count = 0;
  for (const item of experiments) {
    const text = item.textContent.toLowerCase();
    item.hidden = !terms.every(term => text.includes(term));
    if (!item.hidden) count++;
  }
  document.querySelector("#search-status").textContent = search.value.trim()
    ? (count ? `${count} matching experiment groups` : "No matches. Try a dataset or metric such as Laval or latency.")
    : "";
});

if (navigator.clipboard && window.isSecureContext) {
  for (const command of document.querySelectorAll(".repro-card pre")) {
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "copy-command";
    copy.textContent = "Copy command";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(command.textContent);
        copy.textContent = "Copied";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(command);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = "Command selected";
      }
    });
    command.after(copy);
  }
}
