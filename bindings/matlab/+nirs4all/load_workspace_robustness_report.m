function report = load_workspace_robustness_report(workspace_path, robustness_id)
%LOAD_WORKSPACE_ROBUSTNESS_REPORT Read a robustness report that save_workspace_robustness_report kept, in any language.
report = nirs4all.internal.loadRecord(workspace_path, 'robustness', robustness_id);
end
