#!/usr/bin/env python


def convert_mdata(mdata, task_types=["train", "model_devi", "fp"]):
    """Convert mdata for DP-GEN main process.
    New convension is like mdata["fp"]["machine"],
    DP-GEN needs mdata["fp_machine"].

    Notice that we deprecate the function which can automatically select one most avalaible machine,
    since this function was only used by Angus, and only supports for Slurm.
    In the future this can be implemented.

    Parameters
    ----------
    mdata : dict
        Machine parameters to be converted.
    task_types : list of string
        Type of tasks, default is ["train", "model_devi", "fp"]

    Returns
    -------
    dict
        mdata converted
    """
    for task_type in task_types:
        if task_type in mdata:
            if isinstance(mdata[task_type], dict):
                task_data = mdata[task_type]
            elif isinstance(mdata[task_type], (list, tuple)):
                task_data = mdata[task_type][0]
            else:
                raise TypeError(f"mdata/{task_type} should be dict or list!")
            for key, item in task_data.items():
                if "comments" not in key:
                    mdata[task_type + "_" + key] = item
            resources = task_data["resources"]
            max_node = max_node_of(resources, task_type)
            if max_node is not None:
                # dpdispatcher groups the tasks by the group_size of the
                # resources and needs the key; with max_node every
                # submission of the stage sets it (run._tasks_per_job)
                resources = {k: v for k, v in resources.items() if k != "max_node"}
                resources.setdefault("group_size", 1)
                mdata[task_type + "_" + "resources"] = resources
                mdata[task_type + "_" + "max_node"] = max_node
            group_size = resources.get("group_size", 1)
            if group_size == 1:
                group_size = task_data.get("group_size", 1)
            mdata[task_type + "_" + "group_size"] = group_size
    return mdata


def max_node_of(resources, stage):
    """The max_node in the resources of a stage, None without one.

    max_node spreads the tasks of the stage evenly over at most that many
    jobs (a node each); group_size puts a fixed number of tasks in every
    job. Only one of the two can be given.
    """
    if "max_node" in resources and "group_size" in resources:
        raise ValueError(
            f"machine.json/{stage}/resources: max_node and group_size cannot be given "
            "together. max_node spreads the tasks of the stage evenly over at most "
            "max_node jobs; group_size puts group_size tasks in every job"
        )
    return resources.get("max_node")
