# ------------------------------------------------------------------
# Binomial negativa con efecto espacial BYM2 (INLA), 2018-2020
# Hurto a residencia por barrio en Medellín.
# Misma especificación que la NB2 de 03_modelos_globales.ipynb:
#   hurto_res ~ log_tasa_hurto_per + viirs + estrato_moda + offset(log viviendas)
# Salidas: Scripts/salidas/bym2/resumen_bym2.csv, efectos_bym2.csv
# ------------------------------------------------------------------
suppressPackageStartupMessages({
  library(sf); library(spdep); library(INLA)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) > 0) args[1] else "."
OUT  <- file.path(ROOT, "Scripts", "salidas", "bym2")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

panel <- st_read(file.path(ROOT, "Datos", "Bases consolidadas", "barrios_final.gpkg"), quiet = TRUE)
panel$log_tasa_hurto_per <- log1p(panel$hurto_per / panel$poblacion * 1000)
panel$log_viv <- log(panel$viviendas)

# Grafo de contigüidad Queen (la geometría es la misma en los tres años)
g18 <- panel[panel$year == 2018, ]
g18 <- g18[order(g18$codigo_barrio), ]
nb  <- poly2nb(g18, queen = TRUE)
cat("Unidades:", length(nb), " sin vecinos:", sum(card(nb) == 0),
    " componentes:", n.comp.nb(nb)$nc, "\n")
graph_file <- file.path(OUT, "medellin_queen.graph")
nb2INLA(graph_file, nb)
W <- nb2listw(nb, style = "W")

# Priors de complejidad penalizada (Simpson et al., 2017; Riebler et al., 2016)
hyper_bym2 <- list(
  prec = list(prior = "pc.prec", param = c(1, 0.01)),   # P(sd > 1) = 0.01
  phi  = list(prior = "pc",      param = c(0.5, 2/3))   # P(phi < 0.5) = 2/3
)
covs <- "log_tasa_hurto_per + viirs + estrato_moda"
f_nb   <- as.formula(paste("hurto_res ~", covs))
f_bym2 <- as.formula(paste("hurto_res ~", covs,
  "+ f(id, model = 'bym2', graph = graph_file, scale.model = TRUE, constr = TRUE, hyper = hyper_bym2)"))

ctrl <- list(dic = TRUE, waic = TRUE, cpo = TRUE, config = FALSE)
resumen <- list(); efectos <- list()

for (y in c(2018, 2019, 2020)) {
  d <- panel[panel$year == y, ]
  d <- st_drop_geometry(d[order(d$codigo_barrio), ])
  stopifnot(identical(d$codigo_barrio, g18$codigo_barrio))
  d$id <- seq_len(nrow(d))

  m0 <- inla(f_nb, family = "nbinomial", data = d, offset = log_viv,
             control.compute = ctrl, control.predictor = list(compute = TRUE, link = 1))
  m1 <- inla(f_bym2, family = "nbinomial", data = d, offset = log_viv,
             control.compute = ctrl, control.predictor = list(compute = TRUE, link = 1))

  # Moran de los residuos de Pearson (con la media ajustada)
  moran_res <- function(m) {
    mu <- m$summary.fitted.values$mean
    size <- m$summary.hyperpar[1, "mean"]          # parámetro de tamaño NB
    r <- (d$hurto_res - mu) / sqrt(mu + mu^2 / size)
    mt <- moran.mc(r, W, nsim = 999)
    c(I = unname(mt$statistic), p = mt$p.value)
  }
  mr0 <- moran_res(m0); mr1 <- moran_res(m1)

  # Verificación y recálculo de CPO si hay fallas
  cpo_check <- function(m, label) {
    nfail <- sum(m$cpo$failure > 0)
    cat(sprintf("  %s: cpo$failure > 0 en %d de %d observaciones\n", label, nfail, length(m$cpo$failure)))
    if (nfail > 0) {
      cat(sprintf("  %s: recalculando CPO con inla.cpo()...\n", label))
      m <- inla.cpo(m)
      nfail2 <- sum(m$cpo$failure > 0)
      cat(sprintf("  %s: tras inla.cpo(), cpo$failure > 0 en %d observaciones\n", label, nfail2))
    }
    m
  }
  m0 <- cpo_check(m0, "NB")
  m1 <- cpo_check(m1, "NB-BYM2")

  fx <- function(m, mod) {
    s <- m$summary.fixed
    data.frame(year = y, modelo = mod, termino = rownames(s),
               beta = s$mean, irr = exp(s$mean),
               irr_lo = exp(s$`0.025quant`), irr_hi = exp(s$`0.975quant`))
  }
  hp <- m1$summary.hyperpar
  sd_bym <- inla.tmarginal(function(x) 1 / sqrt(x),
                           m1$marginals.hyperpar[["Precision for id"]])
  sd_s <- inla.zmarginal(sd_bym, silent = TRUE)

  res <- rbind(fx(m0, "NB"), fx(m1, "NB-BYM2"))
  res$dic  <- ifelse(res$modelo == "NB", m0$dic$dic,  m1$dic$dic)
  res$waic <- ifelse(res$modelo == "NB", m0$waic$waic, m1$waic$waic)
  res$lcpo <- ifelse(res$modelo == "NB", -sum(log(m0$cpo$cpo)), -sum(log(m1$cpo$cpo)))
  res$cpo_failures <- ifelse(res$modelo == "NB",
                             sum(m0$cpo$failure > 0), sum(m1$cpo$failure > 0))
  res$moran_I <- ifelse(res$modelo == "NB", mr0["I"], mr1["I"])
  res$moran_p <- ifelse(res$modelo == "NB", mr0["p"], mr1["p"])
  res$size    <- ifelse(res$modelo == "NB", m0$summary.hyperpar[1, "mean"], hp[1, "mean"])
  res$phi     <- ifelse(res$modelo == "NB", NA, hp["Phi for id", "mean"])
  res$phi_lo  <- ifelse(res$modelo == "NB", NA, hp["Phi for id", "0.025quant"])
  res$phi_hi  <- ifelse(res$modelo == "NB", NA, hp["Phi for id", "0.975quant"])
  res$sd      <- ifelse(res$modelo == "NB", NA, sd_s$mean)
  res$sd_lo   <- ifelse(res$modelo == "NB", NA, sd_s$quant0.025)
  res$sd_hi   <- ifelse(res$modelo == "NB", NA, sd_s$quant0.975)
  resumen[[as.character(y)]] <- res

  # Efecto espacial total b_i (primeras n filas de f(id)) y su parte estructurada u_i
  n <- nrow(d); re <- m1$summary.random$id
  marg_b <- m1$marginals.random$id[1:n]
  p_pos <- sapply(marg_b, function(mg) 1 - inla.pmarginal(0, mg))
  efectos[[as.character(y)]] <- data.frame(
    year = y, codigo_barrio = d$codigo_barrio,
    b_mean = re$mean[1:n], rr_b = exp(re$mean[1:n]), p_b_pos = p_pos,
    u_mean = re$mean[(n + 1):(2 * n)],
    fitted = m1$summary.fitted.values$mean)

  cat(sprintf("\n==== %d ====\n", y))
  print(res[, c("modelo", "termino", "irr", "irr_lo", "irr_hi")], digits = 4, row.names = FALSE)
  cat(sprintf("NB      DIC %.1f  WAIC %.1f  LCPO %.1f  Moran %.3f (p %.3f)\n",
              m0$dic$dic, m0$waic$waic, -sum(log(m0$cpo$cpo)), mr0["I"], mr0["p"]))
  cat(sprintf("NB-BYM2 DIC %.1f  WAIC %.1f  LCPO %.1f  Moran %.3f (p %.3f)\n",
              m1$dic$dic, m1$waic$waic, -sum(log(m1$cpo$cpo)), mr1["I"], mr1["p"]))
  cat(sprintf("phi %.3f [%.3f, %.3f]   sd %.3f [%.3f, %.3f]\n",
              hp["Phi for id", "mean"], hp["Phi for id", "0.025quant"], hp["Phi for id", "0.975quant"],
              sd_s$mean, sd_s$quant0.025, sd_s$quant0.975))
}

write.csv(do.call(rbind, resumen), file.path(OUT, "resumen_bym2.csv"), row.names = FALSE)
write.csv(do.call(rbind, efectos), file.path(OUT, "efectos_bym2.csv"), row.names = FALSE)
cat("\nListo:", OUT, "\n")
