<!-- Footer on every content slide: hairline rule, project name, page number.
     Hidden on the cover (1) and the Questions slide (14). -->
<script setup>
import { useSlideContext } from '@slidev/client'
const { $page } = useSlideContext()
</script>

<template>
  <div v-if="$page !== 1 && $page !== 14" class="deck-footer">
    <span class="deck-footer-name">The Watcher · Team 4 · HPML Fall 2026</span>
    <span class="deck-footer-num">{{ $page }}</span>
  </div>
</template>

<style>
.deck-footer {
  position: absolute;
  left: 2.2rem;
  right: 2.2rem;
  bottom: 0.55rem;
  height: 1.05rem;
  border-top: 1px solid #e1e6eb;
  display: flex;
  justify-content: flex-end;
  align-items: flex-end;
  gap: 1.2rem;
  font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
  font-size: 0.56rem;
  color: #8a96a3;
  letter-spacing: 0.04em;
  pointer-events: none;
}
.deck-footer-num { color: #0f2b46; font-weight: 700; min-width: 1rem; text-align: right; }
</style>
