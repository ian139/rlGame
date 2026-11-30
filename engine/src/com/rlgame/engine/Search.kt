package com.rlgame.engine

import com.unciv.logic.GameInfo
import com.unciv.logic.civilization.Civilization
import com.unciv.models.ruleset.Policy
import com.unciv.models.ruleset.tech.Technology

/**
 * Plays one civ as Unciv's built-in AI, except for the decisions it is given to search.
 *
 * Called between rounds (when every AI has moved and the spectator is to play). If the civ has
 * a pending choice, it makes it, and the built-in AI then plays the rest of its turn as usual:
 *  - tech:   techsToResearch is empty. The AI fills it only when empty, so ours takes precedence.
 *  - policy: canAdoptPolicy(). We adopt before the AI's automation would.
 *
 * Each choice is made by rollouts. Copy the game, apply the candidate, let every civ play
 * [horizon] rounds as the built-in AI, and score the outcome for our civ
 * ([Rollout.value]: score lead, or a large constant for a win or a loss).
 * Every candidate in one decision uses the same [rollouts] keys (common random numbers),
 * so differences between candidates are not RNG noise.
 *
 * With [rollouts] = 0 the agent is a control: it picks uniformly at random among the same
 * candidates (seeded by gameId and decision number), with no search.
 */
class SearchAgent(
    private val civID: String,
    private val decisions: Set<String>,
    private val horizon: Int,
    private val rollouts: Int,
) {
    var decisionsMade = 0
        private set
    var rolloutTurns = 0L
        private set

    fun beforeTurn(game: GameInfo) {
        val civ = game.getCivilization(civID)
        if (!civ.isAlive()) return

        if ("tech" in decisions && civ.tech.techsToResearch.isEmpty()) {
            val candidates = techCandidates(civ)
            if (candidates.isNotEmpty()) {
                val tech = choose(game, candidates) { g, t -> g.getCivilization(civID).tech.techsToResearch.add(t.name) }
                civ.tech.techsToResearch.add(tech.name)
            }
        }

        if ("policy" in decisions) {
            var guard = 0
            while (civ.policies.canAdoptPolicy() && guard++ < 5) {
                val candidates = policyCandidates(civ)
                if (candidates.isEmpty()) break
                val policy = choose(game, candidates) { g, p -> g.getCivilization(civID).policies.adopt(p) }
                civ.policies.adopt(policy)
            }
        }
    }

    /** The built-in AI's own candidate set: researchable techs in the two cheapest cost groups with nonzero weight. */
    private fun techCandidates(civ: Civilization): List<Technology> {
        val state = civ.state
        val groups = civ.gameInfo.ruleset.technologies.values
            .filter { civ.tech.canBeResearched(it.name) && it.getWeightForAiDecision(state) > 0 }
            .groupBy { it.cost }.toSortedMap().values.toList()
        return groups.take(2).flatten().sortedBy { it.name }
    }

    private fun policyCandidates(civ: Civilization): List<Policy> =
        civ.gameInfo.ruleset.policies.values.filter { civ.policies.isAdoptable(it) }.sortedBy { it.name }

    private fun <T> choose(game: GameInfo, candidates: List<T>, apply: (GameInfo, T) -> Unit): T {
        decisionsMade++
        if (candidates.size == 1) return candidates[0]
        if (rollouts == 0) return candidates[java.util.Random("${game.gameId}/d$decisionsMade".hashCode().toLong()).nextInt(candidates.size)]
        val base = Headless.save(game)
        val decision = decisionsMade
        var best = candidates[0]
        var bestValue = Double.NEGATIVE_INFINITY
        for (candidate in candidates) {
            var total = 0.0
            for (k in 0 until rollouts) {
                val copy = Headless.fromSave(base, "${game.gameId}/d$decision/r$k")
                apply(copy, candidate)
                val result = Rollout.play(copy, civID, horizon)
                rolloutTurns += result.turnsPlayed
                total += result.value
            }
            val value = total / rollouts
            if (value > bestValue) { bestValue = value; best = candidate }
        }
        return best
    }
}

object Rollout {
    class Result(val value: Double, val turnsPlayed: Int)

    private const val DECISIVE = 1e6

    /** Plays [turns] rounds of built-in AI from [game] and values the result for [civID]. */
    fun play(game: GameInfo, civID: String, turns: Int): Result {
        var played = 0
        while (played < turns) {
            game.nextTurn()
            played++
            if (Duel.outcome(game) != null) break
        }
        return Result(value(game, civID), played)
    }

    fun value(game: GameInfo, civID: String): Double {
        val me = game.getCivilization(civID)
        val winner = Duel.outcome(game)
        if (winner != null) return if (winner == civID) DECISIVE else -DECISIVE
        if (!me.isAlive()) return -DECISIVE
        val rival = game.getAliveMajorCivs().filter { it.civID != civID }.maxOfOrNull { it.calculateTotalScore().toDouble() } ?: 0.0
        return me.calculateTotalScore().toDouble() - rival
    }
}
