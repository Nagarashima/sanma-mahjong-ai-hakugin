use super::{PlayerState, SinglePlayerTables};
use crate::algo::agari::{Agari, AgariCalculator};
use crate::algo::point::Point;
use crate::algo::shanten;
use crate::algo::sp::{InitState, SPCalculator};
use crate::tile::Tile;
use crate::vec_ops::vec_add_assign;
use crate::{must_tile, t, tu8, tuz};

use anyhow::{Context, Result, ensure};
use tinyvec::array_vec;

impl PlayerState {
    /// Sanma formal tenpai check: excludes pure 4-in-hand karaten
    /// ("カラテンの形式は手持ち4枚での単騎待ちのみ不可").
    /// Must be called on a 3n+1 hand.
    #[must_use]
    pub fn has_valid_wait_3n1(tehai: &[u8; 34], len_div3: u8) -> bool {
        (0..34).any(|t| {
            // Sanma has no 2m..8m, and a 5th copy of a 4-in-hand tile is not a legal wait.
            if (1..=7).contains(&t) || tehai[t] >= 4 {
                return false;
            }
            let mut tmp = *tehai;
            tmp[t] += 1;
            shanten::calc_all(&tmp, len_div3) == -1
        })
    }

    /// Returns true iff this 3n+1 hand is in formal tenpai under Sanma rules
    /// (at least one wait tile exists with fewer than 4 copies in hand).
    #[must_use]
    pub fn is_formal_tenpai(&self) -> bool {
        if self.shanten > 0 {
            return false;
        }
        // Fast path: if no tile has 4 copies in hand, shanten == 0 guarantees a valid wait.
        if !self.tehai.contains(&4) {
            return true;
        }
        Self::has_valid_wait_3n1(&self.tehai, self.tehai_len_div3)
    }

    /// Used by `BoardState` to check if a player is making 4 kans on his own.
    #[inline]
    #[must_use]
    pub fn kans_count(&self) -> usize {
        self.minkans.len() + self.ankans.len()
    }

    /// Used by `Agent` impls, must be called at 3n+2.
    #[must_use]
    pub fn discard_candidates(&self) -> [bool; 34] {
        let full = self.discard_candidates_aka();
        let mut ret = [false; 34];
        ret.copy_from_slice(&full[..34]);
        ret[tuz!(5m)] |= full[tuz!(5mr)];
        ret[tuz!(5s)] |= full[tuz!(5sr)];
        ret[tuz!(5p)] |= full[tuz!(5pr)];
        ret
    }

    /// Aka dora covered version of `discard_candidates`.
    #[must_use]
    pub fn discard_candidates_aka(&self) -> [bool; 37] {
        assert!(self.last_cans.can_discard, "tehai is not 3n+2");

        let mut ret = [false; 37];

        if self.riichi_accepted[0] {
            let last_self_tsumo = self
                .last_self_tsumo
                .expect("riichi accepted without last self tsumo");
            ret[last_self_tsumo.as_usize()] = true;
            return ret;
        }

        let has_four = self.riichi_declared[0] && self.tehai.contains(&4);
        for (i, count) in self.tehai.iter().copied().enumerate() {
            if count == 0 {
                continue;
            }

            ret[i] = if self.riichi_declared[0] {
                let ok_shanten = if self.shanten == 1 {
                    self.next_shanten_discards[i]
                } else {
                    // shanten must be 0 here according to the rule
                    self.keep_shanten_discards[i]
                };
                if ok_shanten && has_four {
                    let mut tmp = self.tehai;
                    tmp[i] -= 1;
                    Self::has_valid_wait_3n1(&tmp, self.tehai_len_div3)
                } else {
                    ok_shanten
                }
            } else {
                !self.forbidden_tiles[i]
            };
        }

        if ret[tuz!(5m)] && self.akas_in_hand[0] {
            ret[tuz!(5mr)] = true;
            ret[tuz!(5m)] = self.tehai[tuz!(5m)] > 1;
        }
        if ret[tuz!(5p)] && self.akas_in_hand[1] {
            ret[tuz!(5pr)] = true;
            ret[tuz!(5p)] = self.tehai[tuz!(5p)] > 1;
        }
        if ret[tuz!(5s)] && self.akas_in_hand[2] {
            ret[tuz!(5sr)] = true;
            ret[tuz!(5s)] = self.tehai[tuz!(5s)] > 1;
        }

        ret
    }

    /// Must be called at 3n+2.
    ///
    /// The return value indicates the tiles which can make the hand tenpai for
    /// real after being discarded, with the number of future tenpai tiles left
    /// and furiten considered, without depending on any incidental yaku, and is
    /// not affected by the riichi status of the player.
    #[must_use]
    pub fn discard_candidates_with_unconditional_tenpai(&self) -> [bool; 34] {
        let full = self.discard_candidates_with_unconditional_tenpai_aka();
        let mut ret = [false; 34];
        ret.copy_from_slice(&full[..34]);
        ret[tuz!(5m)] |= full[tuz!(5mr)];
        ret[tuz!(5s)] |= full[tuz!(5sr)];
        ret[tuz!(5p)] |= full[tuz!(5pr)];
        ret
    }

    /// Aka dora covered version of `discard_candidates_with_unconditional_tenpai`.
    #[must_use]
    pub fn discard_candidates_with_unconditional_tenpai_aka(&self) -> [bool; 37] {
        assert!(self.last_cans.can_discard, "tehai is not 3n+2");

        let mut ret = [false; 37];

        if self.tiles_left == 0 // haitei
            || self.shanten > 1 // impossible to discard-to-tenpai
            || self.shanten == 1 && !self.has_next_shanten_discard
        {
            return ret;
        }

        if let Some(last_self_tsumo) = self.last_self_tsumo {
            if self.waits[last_self_tsumo.deaka().as_usize()] {
                // already agari and any discard will result in furiten
                return ret;
            }
            if self.riichi_accepted[0] {
                if !self.at_furiten {
                    // already riichi and is not furiten (which is forever)
                    ret[last_self_tsumo.as_usize()] = true;
                }
                return ret;
            }
        } else if shanten::calc_all(&self.tehai, self.tehai_len_div3) == -1 {
            // Ditto but for discard after chi/pon
            return ret;
        }

        let tenpai_discards = if self.shanten == 1 {
            self.next_shanten_discards
        } else {
            self.keep_shanten_discards
        };

        // Replace and test
        tenpai_discards
            .iter()
            .copied()
            .enumerate()
            .filter(|&(tid, b)| b && !self.forbidden_tiles[tid])
            .for_each(|(discard, _)| {
                let mut tehai_3n1 = self.tehai;
                tehai_3n1[discard] -= 1;

                for (tsumo, seen) in self.tiles_seen.iter().copied().enumerate() {
                    if tsumo == discard || tehai_3n1[tsumo] == 4 {
                        continue;
                    }

                    let mut tehai_3n2 = tehai_3n1;
                    tehai_3n2[tsumo] += 1;
                    if shanten::calc_all(&tehai_3n2, self.tehai_len_div3) > -1 {
                        continue;
                    }

                    // Furiten
                    if self.discarded_tiles[tsumo] {
                        ret[discard] = false;
                        break;
                    }

                    // Must be placed after the furiten check above
                    if seen == 4 || ret[discard] {
                        continue;
                    }

                    let agari_calc = AgariCalculator {
                        tehai: &tehai_3n2,
                        is_menzen: self.is_menzen,
                        chis: &self.chis,
                        pons: &self.pons,
                        minkans: &self.minkans,
                        ankans: &self.ankans,
                        bakaze: self.bakaze.as_u8(),
                        jikaze: self.jikaze.as_u8(),
                        winning_tile: tsumo as u8,
                        is_ron: true,
                    };
                    ret[discard] = agari_calc.has_yaku();
                }
            });

        if ret[tuz!(5m)] && self.akas_in_hand[0] {
            ret[tuz!(5mr)] = true;
            ret[tuz!(5m)] = self.tehai[tuz!(5m)] > 1;
        }
        if ret[tuz!(5p)] && self.akas_in_hand[1] {
            ret[tuz!(5pr)] = true;
            ret[tuz!(5p)] = self.tehai[tuz!(5p)] > 1;
        }
        if ret[tuz!(5s)] && self.akas_in_hand[2] {
            ret[tuz!(5sr)] = true;
            ret[tuz!(5s)] = self.tehai[tuz!(5s)] > 1;
        }

        ret
    }

    #[inline]
    #[must_use]
    pub fn yaokyuu_kind_count(&self) -> u8 {
        tuz![1m, 9m, 1p, 9p, 1s, 9s, E, S, W, N, P, F, C]
            .iter()
            .map(|&i| self.tehai[i].min(1))
            .sum()
    }

    #[inline]
    #[must_use]
    pub fn rule_based_ryukyoku(&self) -> bool {
        if !self.last_cans.can_ryukyoku {
            return false;
        }
        self.rule_based_ryukyoku_slow()
    }

    fn rule_based_ryukyoku_slow(&self) -> bool {
        // Do not ryukyoku if the hand is already <= 2 shanten.
        if shanten::calc_all(&self.tehai, self.tehai_len_div3) <= 2 {
            return false;
        }

        // Ryukyoku if we are in the west round, because we usually don't need a
        // big hand to win.
        if self.bakaze == t!(W) {
            return true;
        }

        if self.is_all_last {
            // Ryukyoku if it is all-last and we are oya or we are not the last,
            // because it is hard to decide whether it is appropriate to not
            // ryukyoku.
            if self.oya == 0 || self.rank < 2 {
                return true;
            }

            let mut scores = [-3000 - self.honba as i32 * 100; 3];
            scores[0] = 9000 + self.kyotaku as i32 * 1000 + self.honba as i32 * 200;
            scores[self.oya as usize] = -6000 - self.honba as i32 * 100;
            vec_add_assign(&mut scores, &self.scores);
            return self.get_rank(scores) < 2;
        }

        // Do not ryukyoku if we have >= 10 yaokyuu tiles.
        if self.yaokyuu_kind_count() >= 10 {
            return false;
        }

        // Do not ryukyoku if we have all the jihai kinds.
        if self.tehai[3 * 9..].iter().all(|&c| c > 0) {
            return false;
        }

        // Ryukyoku otherwise.
        true
    }

    #[inline]
    #[must_use]
    pub fn rule_based_agari(&self) -> bool {
        if !self.last_cans.can_agari() {
            return false;
        }
        self.rule_based_agari_slow(
            self.last_cans.can_ron_agari,
            self.rel(self.last_cans.target_actor),
        )
    }

    fn rule_based_agari_slow(&self, is_ron: bool, target_rel: usize) -> bool {
        // Agari if it is not yet all-last, or we are oya ourselves, or we are
        // not the last place at all.
        if !self.is_all_last || self.oya == 0 || self.rank < 2 {
            return true;
        }

        // In Sanma hanchan (arena/game.rs:69), W3 (bakaze == W, kyoku == 2)
        // unconditionally ends the game after a non-oya win even if all scores
        // remain < 40,000. In S3 / W1 / W2, the game continues iff all post-win
        // scores are < 40,000; if nobody currently has >= 40,000, our win either
        // continues sudden death or lifts us to >= 40,000 (escaping last place).
        let is_west_final = self.bakaze.as_u8() > tu8!(W)
            || (self.bakaze == t!(W) && self.kyoku >= 2);
        if !is_west_final && self.scores.iter().all(|&s| s < 40000) {
            return true;
        }

        // Calculate the max theoretical score we can achieve through this agari.
        let max_win_point = if self.riichi_accepted[0] {
            let mut tehai_full = self.tehai;
            if is_ron {
                if let Some(wt) = self.last_kawa_tile {
                    tehai_full[wt.deaka().as_usize()] += 1;
                }
            }
            for t in &self.ankan_overview[0] {
                tehai_full[t.as_usize()] += 4;
            }
            tehai_full[tuz!(N)] += self.nukidoras_owned[0];

            let mut tehai_ordered_by_count: Vec<_> = tehai_full
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .collect();
            tehai_ordered_by_count.sort_unstable_by(|(_, l), (_, r)| r.cmp(l));

            // Try possible uradoras one by one, starting from the most valuable one
            let mut tiles_seen = self.tiles_seen;
            let mut ura_indicators = array_vec!([_; 5]);
            'outer: for (t, _) in tehai_ordered_by_count {
                let ura_ind = must_tile!(t).prev();
                loop {
                    if ura_indicators.len() >= self.dora_indicators.len() {
                        // Break out of all loops.
                        break 'outer;
                    }
                    if tiles_seen[ura_ind.as_usize()] >= 4 {
                        // Try the next most-valuable possible uradora.
                        continue 'outer;
                    }
                    ura_indicators.push(ura_ind);
                    tiles_seen[ura_ind.as_usize()] += 1;
                }
            }

            // `unwrap` is safe because there is a condition guard in
            // `rule_based_agari`.
            self.agari_points(is_ron, &ura_indicators).unwrap()
        } else {
            // ditto
            self.agari_points(is_ron, &[]).unwrap()
        };

        // Calculate the best post-hora situation for us.
        let mut exp_scores = self.scores;
        if is_ron {
            exp_scores[0] +=
                max_win_point.ron + self.kyotaku as i32 * 1000 + self.honba as i32 * 200;
            exp_scores[target_rel] -= max_win_point.ron + self.honba as i32 * 200;
        } else {
            exp_scores[0] += max_win_point.tsumo_total(false)
                + self.kyotaku as i32 * 1000
                + self.honba as i32 * 200;
            exp_scores
                .iter_mut()
                .enumerate()
                .skip(1)
                .for_each(|(idx, s)| {
                    if idx as u8 == self.oya {
                        *s -= max_win_point.tsumo_oya + self.honba as i32 * 100;
                    } else {
                        *s -= max_win_point.tsumo_ko + self.honba as i32 * 100;
                    }
                });
        }

        if !is_west_final && exp_scores.iter().all(|&s| s < 40000) {
            return true;
        }

        self.get_rank(exp_scores) < 2
    }

    /// Err is returned if the hand cannot agari, or cannot retrieve the winning
    /// tile.
    ///
    /// This function should be called immediately, otherwise the state may
    /// change.
    ///
    /// `ura_indicators` is used only when the actor has an accepted riichi.
    pub fn agari_points(&self, is_ron: bool, ura_indicators: &[Tile]) -> Result<Point> {
        ensure!(
            is_ron && self.last_cans.can_ron_agari || self.last_cans.can_tsumo_agari,
            "cannot agari"
        );

        // 天和 / 地和 with stacked yakuman support (Mahjong Soul rules:
        // yakuman stacks with Tenhou/Chiihou, and Tenhou selects the tile
        // yielding the highest point value as the winning tile).
        if !is_ron && self.can_w_riichi {
            let is_oya = self.oya == 0;
            let extra_yakuman = if is_oya {
                let mut best = 0_u8;
                for (tid, &cnt) in self.tehai.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    let calc = AgariCalculator {
                        tehai: &self.tehai,
                        is_menzen: self.is_menzen,
                        chis: &self.chis,
                        pons: &self.pons,
                        minkans: &self.minkans,
                        ankans: &self.ankans,
                        bakaze: self.bakaze.as_u8(),
                        jikaze: self.jikaze.as_u8(),
                        winning_tile: tid as u8,
                        is_ron: false,
                    };
                    if let Some(Agari::Yakuman(n)) = calc.search_yakus() {
                        best = best.max(n);
                    }
                }
                best
            } else if let Some(wt) = self.last_self_tsumo {
                let calc = AgariCalculator {
                    tehai: &self.tehai,
                    is_menzen: self.is_menzen,
                    chis: &self.chis,
                    pons: &self.pons,
                    minkans: &self.minkans,
                    ankans: &self.ankans,
                    bakaze: self.bakaze.as_u8(),
                    jikaze: self.jikaze.as_u8(),
                    winning_tile: wt.deaka().as_u8(),
                    is_ron: false,
                };
                match calc.search_yakus() {
                    Some(Agari::Yakuman(n)) => n,
                    _ => 0,
                }
            } else {
                0
            };
            return Ok(Point::yakuman(is_oya, 1 + extra_yakuman as i32));
        }

        let winning_tile = if is_ron {
            self.last_kawa_tile
        } else {
            self.last_self_tsumo
        }
        .context("cannot find the winning tile")?;

        let additional_hans = if is_ron {
            [
                self.riichi_accepted[0],       // 立直
                self.is_w_riichi,              // 両立直
                self.at_ippatsu,               // 一发
                self.tiles_left == 0,          // 河底撈魚
                self.chankan_chance.is_some(), // 槍槓
            ]
            .iter()
            .filter(|&&b| b)
            .count() as u8
        } else {
            [
                self.riichi_accepted[0],                  // 立直
                self.is_w_riichi,                         // 両立直
                self.at_ippatsu,                          // 一发
                self.is_menzen,                           // 門前清自摸和
                self.tiles_left == 0 && !self.at_rinshan, // 海底摸月
                self.at_rinshan,                          // 嶺上開花
            ]
            .iter()
            .filter(|&&b| b)
            .count() as u8
        };

        let mut tehai = self.tehai;
        let mut final_doras_owned = self.doras_owned[0];
        if is_ron {
            let tid = winning_tile.deaka().as_usize();
            tehai[tid] += 1;
            final_doras_owned += self.dora_factor[tid];
            if winning_tile.is_aka() {
                final_doras_owned += 1;
            };
        }
        if self.riichi_accepted[0] {
            final_doras_owned += ura_indicators
                .iter()
                .map(|&ura| {
                    let next = ura.next();
                    let mut count = tehai[next.as_usize()];
                    if self.ankan_overview[0].contains(&next) {
                        count += 4;
                    }
                    if next == t!(N) {
                        count += self.nukidoras_owned[0];
                    }
                    count
                })
                .sum::<u8>();
        }

        let agari_calc = AgariCalculator {
            tehai: &tehai,
            is_menzen: self.is_menzen,
            chis: &self.chis,
            pons: &self.pons,
            minkans: &self.minkans,
            ankans: &self.ankans,
            bakaze: self.bakaze.as_u8(),
            jikaze: self.jikaze.as_u8(),
            winning_tile: winning_tile.deaka().as_u8(),
            is_ron,
        };
        let agari = match agari_calc.agari(additional_hans, final_doras_owned) {
            Some(a) => a,
            None => {
                eprintln!(
                    "[AGARI_PANIC] tehai={:?} winning={} is_ron={} is_menzen={} \
                     chis={:?} pons={:?} minkans={:?} ankans={:?} bakaze={} jikaze={} \
                     oya={} riichi_accepted={} at_rinshan={} tiles_left={} can_w_riichi={} \
                     add_hans={} doras={}",
                    tehai, winning_tile, is_ron, self.is_menzen,
                    self.chis, self.pons, self.minkans, self.ankans,
                    self.bakaze, self.jikaze, self.oya,
                    self.riichi_accepted[0], self.at_rinshan, self.tiles_left, self.can_w_riichi,
                    additional_hans, final_doras_owned,
                );
                anyhow::bail!("not a hora hand");
            }
        };

        Ok(agari.point(self.oya == 0))
    }

    /// Calculate the actual shanten at this point. Unlike `self.shanten`, this
    /// function properly calculates the shanten at 3n+2, which follows the
    /// definition of shanten most people acknowledge.
    pub fn real_time_shanten(&self) -> i8 {
        if !self.last_cans.can_discard {
            // 3n+1, `self.shanten` is accurate.
            return self.shanten;
        }

        if self.shanten > 0 {
            // 3n+2, not tenpai, shanten is `self.shanten - 1` if there is any
            // discard that can decrease the shanten number.
            return if self.has_next_shanten_discard {
                self.shanten - 1
            } else {
                self.shanten
            };
        }

        if let Some(tile) = self.last_self_tsumo {
            // 3n+2, tenpai after tsumo.
            return if self.waits[tile.deaka().as_usize()] {
                -1
            } else {
                0
            };
        }

        // 3n+2, tenpai after chi or pon. `self.shanten` is 0, but the actual
        // shanten could be 0 or -1.
        //
        // At 223m 55p 45s, `self.shanten` is 1. After 6s chi, `self.shanten`
        // becomes 0 because `update_shanten` is always called after a chi/pon
        // event. The actual shanten is 0 as well.
        //
        // At 123m 55p 45s, `self.shanten` is 0. After 6s chi, `self.shanten`
        // becomes 0 because `update_shanten` clamps the value to be >= 0. The
        // actual shanten is -1.
        shanten::calc_all(&self.tehai, self.tehai_len_div3)
    }

    /// Can be called at both 3n+1 and 3n+2, but `self.real_time_shanten` must
    /// be >= 0 and `self.tiles_left` must be >= 4.
    ///
    /// This function is currently highly internal.
    pub(super) fn single_player_tables(&self) -> Result<SinglePlayerTables> {
        ensure!(self.tiles_left >= 1, "need at least one more tsumo");

        let cur_shanten = self.real_time_shanten();
        ensure!(cur_shanten >= 0, "can't calculate an agari hand");

        let mut can_discard = self.last_cans.can_discard;
        let (tsumos_left, calc_haitei) = if can_discard {
            ((self.tiles_left / 3).min(17), self.tiles_left.is_multiple_of(3))
        } else {
            let target = self.rel(self.last_cans.target_actor) as u8;
            let dist = 3 - target;
            if self.tiles_left >= dist {
                let tiles_left_after = self.tiles_left - dist;
                (
                    (tiles_left_after / 3 + 1).min(17),
                    tiles_left_after.is_multiple_of(3),
                )
            } else {
                (0, false)
            }
        };
        ensure!(tsumos_left >= 1, "need at least one more tsumo");

        let num_doras_in_tehai: u8 = self
            .dora_indicators
            .iter()
            .map(|ind| self.tehai[ind.next().as_usize()])
            .sum();
        let num_akas = self.akas_in_hand.iter().filter(|&&b| b).count() as u8;
        let num_doras_in_fuuro = self.doras_owned[0].saturating_sub(num_doras_in_tehai + num_akas);
        let prefer_riichi = self.scores[0] >= 1000;
        let calc_double_riichi = can_discard && self.can_w_riichi;

        // If the player has an accepted riichi and has just dealt a tile
        // (can_discard) that can't win (cur_shanten >= 0), treat the hand as if
        // the tile has been discarded.
        let mut tehai = self.tehai;
        let mut akas_in_hand = self.akas_in_hand;
        let is_discard_after_riichi = can_discard && self.riichi_accepted[0];
        if is_discard_after_riichi {
            let last_tsumo = self.last_self_tsumo.unwrap();
            tehai[last_tsumo.deaka().as_usize()] -= 1;
            match last_tsumo.as_u8() {
                tu8!(5mr) => akas_in_hand[0] = false,
                tu8!(5pr) => akas_in_hand[1] = false,
                tu8!(5sr) => akas_in_hand[2] = false,
                _ => (),
            }
            can_discard = false;
        }

        let init_state = InitState {
            tehai,
            akas_in_hand,
            tiles_seen: self.tiles_seen,
            akas_seen: self.akas_seen,
        };
        let sp_calc = SPCalculator {
            tehai_len_div3: self.tehai_len_div3,
            is_menzen: self.is_menzen,
            chis: &self.chis,
            pons: &self.pons,
            minkans: &self.minkans,
            ankans: &self.ankans,
            bakaze: self.bakaze.as_u8(),
            jikaze: self.jikaze.as_u8(),
            num_doras_in_fuuro,
            prefer_riichi,
            dora_indicators: &self.dora_indicators,
            calc_double_riichi,
            calc_haitei,
            sort_result: true,
            maximize_win_prob: false,
            calc_tegawari: false,
            calc_shanten_down: false,
        };

        let mut max_ev_table = sp_calc.calc(init_state, can_discard, tsumos_left, cur_shanten)?;
        if is_discard_after_riichi {
            max_ev_table[0].tile = self.last_self_tsumo.unwrap();
        }

        Ok(SinglePlayerTables { max_ev_table })
    }
}
