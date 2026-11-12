! OpenACC port of jacobi_poisson.F90 (same problem, same numerics).
!   -Laplace(u) = f on the unit square, u = 0 on the boundary,
!   f = sin(2 pi x) sin(2 pi y), exact u = f / (8 pi^2).
!
! Precision is a compile-time switch as in the CPU version (default FP64, -DFP32 for FP32).
! The !$acc lines are ordinary comments for a compiler without OpenACC, so the
! logic can be read (and checked on a CPU) without a GPU.
!
! Data strategy:
!   - a, b, g are copied to the device ONCE (!$acc data) and stay there for all sweeps;
!   - the two sweeps per loop pass alternate a->b and b->a, no host/device traffic inside the loop;
!   - results are copied back once, at the end of the data region.
!
! Usage: ./jacobi_fpXX_acc [N] [iterations] [out_file] [ref_file]
!   N           interior nodes per direction (default 100)
!   iterations  number of Jacobi sweeps, rounded up to an even number;
!               0 or "-" = default 8*(N+1)^2
!   out_file    write the solution (FP64, raw stream); "-" = skip
!   ref_file    solution file of a reference run (e.g. the CPU FP64 build); "-" = none
! Output: one CSV line
!   precision,N,iterations,last_update,l2_exact,max_exact,l2_ref,time_s,Mupdates_per_s,time_total_s
! time_s       = the sweep loop only, data already on the device
! time_total_s = the same plus host<->device transfers (device start-up excluded)

module precision_acc_mod
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none
#ifdef FP32
  integer, parameter :: wp = real32
  character(len=*), parameter :: prec_name = "FP32-ACC"
#else
  integer, parameter :: wp = real64
  character(len=*), parameter :: prec_name = "FP64-ACC"
#endif
end module precision_acc_mod

module jacobi_acc_mod
  use precision_acc_mod, only: wp
  implicit none
contains

  ! One Jacobi sweep on the device. g already holds h^2 * f.
  ! Explicit-shape dummies: contiguous, no array descriptor to manage on the GPU.
  subroutine sweep(n, uin, uout, g)
    integer, intent(in) :: n
    real(wp), intent(in)    :: uin(0:n+1,0:n+1), g(0:n+1,0:n+1)
    real(wp), intent(inout) :: uout(0:n+1,0:n+1)
    integer :: i, j
    !$acc parallel loop collapse(2) present(uin, uout, g)
    do j = 1, n
      do i = 1, n
        uout(i,j) = 0.25_wp * (uin(i-1,j) + uin(i+1,j) + uin(i,j-1) + uin(i,j+1) + g(i,j))
      end do
    end do
  end subroutine sweep

end module jacobi_acc_mod

program jacobi_poisson_acc
  use, intrinsic :: iso_fortran_env, only: real64, int64
  use precision_acc_mod
  use jacobi_acc_mod
#ifdef _OPENACC
  use openacc
#endif
  implicit none

  integer :: n, n_iter, k, i, j, u_io
  real(real64) :: h, x, y, pi, uex, d, l2, linf, t_s, t_tot, mups, last_update, l2ref
  real(real64), allocatable :: ref(:,:)
  real(wp), allocatable :: a(:,:), b(:,:), g(:,:)
  integer(int64) :: c0, c1, c2, c3, rate
  character(len=256) :: arg, out_file, ref_file
  character(len=12) :: ref_txt

  ! ---- command line --------------------------------------------------
  n = 100
  if (command_argument_count() >= 1) then
    call get_command_argument(1, arg); read(arg, *) n
  end if
  n_iter = 0
  if (command_argument_count() >= 2) then
    call get_command_argument(2, arg)
    if (trim(arg) /= "-") read(arg, *) n_iter
  end if
  if (n_iter <= 0) n_iter = 8 * (n + 1)**2
  n_iter = 2 * ((n_iter + 1) / 2)
  out_file = "-";  ref_file = "-"
  if (command_argument_count() >= 3) call get_command_argument(3, out_file)
  if (command_argument_count() >= 4) call get_command_argument(4, ref_file)

  pi = 4.0_real64 * atan(1.0_real64)
  h  = 1.0_real64 / real(n + 1, real64)

  ! ---- setup on the host (identical to the CPU version) ----------------
  allocate(a(0:n+1,0:n+1), b(0:n+1,0:n+1), g(0:n+1,0:n+1))
  a = 0.0_wp;  b = 0.0_wp;  g = 0.0_wp
  do j = 1, n
    y = real(j, real64) * h
    do i = 1, n
      x = real(i, real64) * h
      g(i,j) = real(h * h * sin(2.0_real64*pi*x) * sin(2.0_real64*pi*y), wp)
    end do
  end do

  ! ---- start the device now, so its start-up cost is not timed ----------
#ifdef _OPENACC
  call acc_init(acc_get_device_type())
#endif

  call system_clock(c0, rate)
  !$acc data copyin(g) copy(a, b)
  call system_clock(c1)
  do k = 1, n_iter, 2
    call sweep(n, a, b, g)
    call sweep(n, b, a, g)
  end do
  !$acc wait
  call system_clock(c2)
  !$acc end data
  call system_clock(c3)
  t_s   = real(c2 - c1, real64) / real(rate, real64)
  t_tot = real(c3 - c0, real64) / real(rate, real64)

  ! a is iterate n_iter, b is iterate n_iter-1 (both back on the host)
  last_update = real(maxval(abs(a(1:n,1:n) - b(1:n,1:n))), real64)

  ! ---- error vs exact solution, always in FP64 -----------------------
  l2 = 0.0_real64;  linf = 0.0_real64
  do j = 1, n
    y = real(j, real64) * h
    do i = 1, n
      x = real(i, real64) * h
      uex = sin(2.0_real64*pi*x) * sin(2.0_real64*pi*y) / (8.0_real64*pi*pi)
      d = real(a(i,j), real64) - uex
      l2 = l2 + d*d
      linf = max(linf, abs(d))
    end do
  end do
  l2 = h * sqrt(l2)

  ! ---- optional: save the solution / compare with a reference run -----
  if (trim(out_file) /= "-") then
    open(newunit=u_io, file=trim(out_file), access="stream", form="unformatted", &
         status="replace", action="write")
    write(u_io) real(a(1:n,1:n), real64)
    close(u_io)
  end if
  ref_txt = "NA"
  if (trim(ref_file) /= "-") then
    allocate(ref(n,n))
    open(newunit=u_io, file=trim(ref_file), access="stream", form="unformatted", &
         status="old", action="read")
    read(u_io) ref
    close(u_io)
    l2ref = h * sqrt(sum((real(a(1:n,1:n), real64) - ref)**2))
    write(ref_txt, '(ES11.4)') l2ref
    ref_txt = adjustl(ref_txt)
  end if

  mups = real(n, real64)**2 * real(n_iter, real64) / t_s / 1.0e6_real64

  write(*,'(A,",",I0,",",I0,",",ES10.3,",",ES11.4,",",ES11.4,",",A,",",F0.4,",",F0.1,",",F0.4)') &
       prec_name, n, n_iter, last_update, l2, linf, trim(ref_txt), t_s, mups, t_tot
end program jacobi_poisson_acc
