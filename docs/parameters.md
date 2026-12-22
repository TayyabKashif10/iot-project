# Parameters and where they come from

"Assumption" means a plausible engineering value we chose ourselves. The experiments sweep the ones the conclusions depend on.

| Setting | Default | Source |
|---|---|---|
| `policy.emergency_decel` | 5.0 m/s² | UN Regulation 152, 5.2.1.2: emergency braking demand "of at least 5.0 m/s²" |
| Warning before emergency braking | 0.8 s | UN R152, 5.2.1.1. A reference value only; not enforced. Measured lead times can be compared with it |
| `beacon.rate_hz` | 10 Hz | Upper end of the ETSI range (EN 302 637-2, 6.1.3: 100 ms to 1000 ms) |
| ETSI adaptive rule | 4°, 4 m, 0.5 m/s | EN 302 637-2 V1.3.0 (draft, 2013), 6.1.3. Simplified: no congestion-control input, no N_GenCam rule |
| `radio.delay` | 20 ms | Assumption, within the 50 ms the ETSI text allows for generation alone; swept in E3 |
| `radio.range` (simple model) | 300 m | Assumption; the physical model derives range from power |
| Corner path loss | VirtualSource11p | Mangel, Klemp, Hartenstein (2011), EURASIP JWCN 2011:182 |
| `radio.nlos_sigma_db` | 4.1 dB, normal | Same paper, section 3.3 |
| `radio.los_nakagami_m` | 1.05 | Same paper, section 3.3 |
| `radio.sensitivity_dbm` | −92 dBm | Same paper, section 3.1 |
| `radio.tx_power_dbm`, `system_loss_db` | 20 dBm, 1.75 dB | Same paper, section 2.4 and figure 15 |
| `radio.nlos_break_m` | 180 m | Same paper, section 3.2 |
| `radio.los_exponent` | 2.0 | Free space, as fitted in the same paper |
| `radio.packet_bytes`, `bitrate_mbps` | 350 B, 6 Mbit/s | Assumption: message plus security overhead |
| `radio.hidden_fraction` | 0.3 | Assumption: share of channel load that carrier sensing does not protect against |
| `policy.reaction_median` | 1.25 s | Green (2000): 1.25 s for unexpected but common signals, 1.5 s for surprises |
| `policy.reaction_log_sd` | 0.25 | Assumption (log-normal spread) |
| `policy.driver_decel` | 6 m/s² | Assumption |
| `vehicle.*` size | 4.8 m × 1.8 m | Assumption: mid-size car |
| `vehicle.max_decel` | 8 m/s² | Assumption: dry road; ±1.5 m/s² between cars in platoons and traffic |
| Brake dead time and lag | 0.1 s, 0.15 s | Assumption |
| `sensor.range`, `fov_deg` | 80 m, 360° | Assumption; generous to the local-only baseline |
| `sensor` noise | 0.2 m, 0.2 m/s, 1.5° | Assumption |
| `sensor.confirm_frames` | 3 at 10 Hz | Assumption: a track needs three sightings |
| `gnss.bias_std` | 0.5 m | Assumption; swept in E9 |
| `policy.brake_decel`, `priority_brake_decel`, `warn_decel` | see `configs/calibrated.yaml` | Chosen by `scripts/calibrate.py`, same procedure for both arms |
| `policy.creep_after`, `creep_speed` | 3 s, 2 m/s | Assumption: how a standoff between two stopped cars is resolved |
| `policy.margin_*` | 1 m ahead, 2 m crossing, 0.3 m sideways | Assumption |

The message layout is *modelled on* the SAE J2735 basic safety message. We did not have access to the standard's
text, so field sizes and resolutions are our own.
