# ZeRO Configuration Documentation Improvements

This document outlines the proposed improvements to the DeepSpeed ZeRO configuration documentation based on static analysis of the source code.

## Issues Identified

### 1. Missing Default Value Documentation for `overlap_comm`

**Current State**: The `overlap_comm` parameter accepts `None` as a valid value, but this is not documented.

**Source Code Location**: `deepspeed/runtime/zero/config.py:172`

**Current Behavior**:
```python
overlap_comm: Optional[bool] = None  # None for dynamic default value

@model_validator(mode="after")
def overlap_comm_valid(self):
    if self.overlap_comm is None:
        # Dynamic default value logic
        if self.stage == ZeroStageEnum.gradients:
            self.overlap_comm = True
        elif self.stage == ZeroStageEnum.weights:
            self.overlap_comm = False
```

**Proposed Documentation Change**:
```markdown
### `overlap_comm`

**Type**: `Optional[bool]`  
**Default**: `None` (dynamic based on ZeRO stage)

Controls whether to overlap gradient reduction with backward computation.

**Behavior**:
- If `None` (default): Automatically determined based on ZeRO stage
  - ZeRO Stage 2: `True` (overlap enabled)
  - ZeRO Stage 3: `False` (overlap disabled)
- If `True`: Always overlap communication with computation
- If `False`: Never overlap (synchronous communication)

**Example**:
```json
{
  "zero_optimization": {
    "stage": 2,
    "overlap_comm": null  // Use default (True for Stage 2)
  }
}
```
```

---

### 2. Missing Subfield Documentation for `offload_optimizer`

**Current State**: The `offload_optimizer` parameter is documented as enabling optimizer state offloading, but the individual subfields are not documented.

**Source Code Location**: `deepspeed/runtime/zero/offload_config.py`

**Available Subfields** (from source):
```python
class DeepSpeedZeroOffloadOptimizerConfig(DeepSpeedConfigModel):
    device: OffloadDeviceEnum = "none"  # "none", "cpu", "nvme"
    nvme_path: Optional[Path] = None
    buffer_count: int = Field(4, ge=0)
    pin_memory: bool = False
    pipeline_read: bool = False
    pipeline_write: bool = False
    fast_init: bool = False
    ratio: float = Field(1.0, ge=0.0, le=1.0)
    super_offload: bool = False
    cpuadam_cores_perc: float = Field(0.8, ge=0.0, le=1.0)
```

**Proposed Documentation Change**:
```markdown
### `offload_optimizer`

**Type**: `Optional[DeepSpeedZeroOffloadOptimizerConfig]`  
**Default**: `None`

Enables offloading of optimizer states to CPU or NVMe, and optimizer computation to CPU. Valid for ZeRO stage 1, 2, and 3.

#### Subfields

| Subfield | Type | Default | Description |
|----------|------|---------|-------------|
| `device` | `string` | `"none"` | Device for optimizer state. Options: `"none"`, `"cpu"`, `"nvme"` |
| `nvme_path` | `string` | `null` | Filesystem path for NVMe device (required when `device="nvme"`) |
| `buffer_count` | `int` | `4` | Number of buffers in buffer pool for NVMe offloading |
| `pin_memory` | `bool` | `false` | Use page-locked CPU memory (faster but more memory usage) |
| `pipeline_read` | `bool` | `false` | Overlap read of next tile with computation |
| `pipeline_write` | `bool` | `false` | Overlap write of previous tile with computation |
| `fast_init` | `bool` | `false` | Enable fast optimizer initialization for NVMe |
| `ratio` | `float` | `1.0` | Percentage of offloaded optimizer states to CPU Adam (ZeRO Stage 3 only) |
| `super_offload` | `bool` | `false` | Enable high-performance CPU offloading for Superchips (ZeRO Stage 3 only) |
| `cpuadam_cores_perc` | `float` | `0.8` | Percentage of CPU cores to use for CPU Adam (requires `super_offload=true`) |

#### Examples

**CPU Offload (ZeRO Stage 2)**:
```json
{
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    }
  }
}
```

**NVMe Offload (ZeRO Stage 3)**:
```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "nvme",
      "nvme_path": "/nvme",
      "buffer_count": 8,
      "pin_memory": true
    }
  }
}
```
```

---

## Implementation Notes

These documentation improvements can be implemented as follows:

1. **File to modify**: `docs/_pages/config-json.md` or `docs/_pages/zero.md`
2. **Changes needed**:
   - Add detailed documentation for `overlap_comm` parameter with dynamic default behavior
   - Add complete subfield documentation for `offload_optimizer`
   - Add deprecation notices for old parameters (`cpu_offload`, etc.)
   - Add migration examples showing old vs new configuration format

3. **Validation**: After changes, verify the documentation matches the source code in:
   - `deepspeed/runtime/zero/config.py`
   - `deepspeed/runtime/zero/offload_config.py`
